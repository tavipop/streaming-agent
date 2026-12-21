"""Knowledge store: persists ontology extractions in a write-enabled Neo4j database. No SDK types.

One graph, two layers. The ontology (TBox) holds `Class`, `RelationType` and `PropertyKey` nodes
and `SUBCLASS_OF` links. The facts (ABox) hold `Entity` nodes with `INSTANCE_OF` to their class,
native typed relationships between entities, and `Source` nodes (one per session turn) with
`MENTIONS` to every entity an upsert touched.

Every upsert runs as small fixed, parameterized statements inside one managed write transaction;
Python decides how each entity resolves, so the rules are testable with a fake driver. LLM text
only ever reaches Cypher as a parameter: relationship types go through `apoc.merge.relationship`
(the server needs APOC Core), after a re-check against `RELATION_TYPE_RE`. Entity properties are
stored as `prop_<key>` node properties so they can never overwrite reserved keys.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from neo4j import (
    READ_ACCESS,
    WRITE_ACCESS,
    Driver,
    GraphDatabase,
    ManagedTransaction,
    Query,
    unit_of_work,
)
from neo4j.exceptions import (
    AuthError,
    ConfigurationError,
    ConnectionPoolError,
    DatabaseUnavailable,
    Neo4jError,
    ServiceUnavailable,
    SessionExpired,
)

from streaming_agent.config import AgentConfig
from streaming_agent.knowledge.model import (
    RELATION_TYPE_RE,
    ExtractedEntity,
    ExtractedRelation,
    ExtractedSubclass,
    Extraction,
    VocabularyEntry,
    normalize_entity_name,
)

UNAVAILABLE_MESSAGE = "knowledge store unavailable"
PROPERTY_PREFIX = "prop_"
FULLTEXT_INDEX = "knowledge_entity_names"
# Near-match tuning for [:POSSIBLY_SAME_AS]; ITEM-9 consolidation reviews these links.
POSSIBLE_MATCH_LIMIT = 3
POSSIBLE_MATCH_MIN_SCORE = 0.5

_UNAVAILABLE_ERRORS: tuple[type[Exception], ...] = (
    ServiceUnavailable,
    SessionExpired,
    ConfigurationError,
    ConnectionPoolError,
    AuthError,
    DatabaseUnavailable,
)
_DATABASE_NOT_FOUND = "Neo.ClientError.Database.DatabaseNotFound"
# The meta-model's own links; an extracted relation may never use them as its type.
RESERVED_RELATION_TYPES = frozenset(
    {"INSTANCE_OF", "SUBCLASS_OF", "MENTIONS", "POSSIBLY_SAME_AS", "MERGED_INTO"}
)

_SCHEMA_STATEMENTS = (
    "CREATE CONSTRAINT knowledge_class_name IF NOT EXISTS FOR (n:Class) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT knowledge_relation_type_name IF NOT EXISTS "
    "FOR (n:RelationType) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT knowledge_property_key_name IF NOT EXISTS "
    "FOR (n:PropertyKey) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT knowledge_entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT knowledge_source_id IF NOT EXISTS FOR (n:Source) REQUIRE n.id IS UNIQUE",
    "CREATE FULLTEXT INDEX knowledge_entity_names IF NOT EXISTS "
    "FOR (n:Entity) ON EACH [n.name, n.aliases]",
)
_APOC_CHECK = "RETURN apoc.version() AS version"
_AWAIT_INDEXES = "CALL db.awaitIndexes($timeout)"

_MERGE_CLASSES = """
UNWIND $items AS item
OPTIONAL MATCH (existing:Class {name: item.name})
WITH item, existing IS NULL AS created
MERGE (c:Class {name: item.name})
ON CREATE SET c.status = 'active', c.created_at = $now, c.usage_count = 0
SET c.usage_count = coalesce(c.usage_count, 0) + 1,
    c.description = CASE WHEN coalesce(c.description, '') = ''
                         THEN item.description ELSE c.description END
RETURN item.name AS name, created
"""

_MERGE_RELATION_TYPES = """
UNWIND $items AS item
OPTIONAL MATCH (existing:RelationType {name: item.name})
WITH item, existing IS NULL AS created
MERGE (t:RelationType {name: item.name})
ON CREATE SET t.status = 'active', t.created_at = $now, t.usage_count = 0,
              t.domain = [], t.range = []
SET t.usage_count = coalesce(t.usage_count, 0) + 1,
    t.description = CASE WHEN coalesce(t.description, '') = ''
                         THEN item.description ELSE t.description END,
    t.domain = coalesce(t.domain, [])
               + [x IN item.domain WHERE NOT x IN coalesce(t.domain, [])],
    t.range = coalesce(t.range, [])
              + [x IN item.range WHERE NOT x IN coalesce(t.range, [])]
RETURN item.name AS name, created
"""

_MERGE_PROPERTY_KEYS = """
UNWIND $names AS name
MERGE (p:PropertyKey {name: name})
ON CREATE SET p.status = 'active', p.created_at = $now, p.usage_count = 0
SET p.usage_count = coalesce(p.usage_count, 0) + 1
"""

_SUBCLASS_REVERSE_EXISTS = """
MATCH (:Class {name: $super})-[back:SUBCLASS_OF]->(:Class {name: $sub})
RETURN count(back) AS n
"""

_MERGE_SUBCLASS = """
MATCH (sub:Class {name: $sub}), (sup:Class {name: $super})
MERGE (sub)-[:SUBCLASS_OF]->(sup)
"""

_RESOLVE_ENTITY = """
MATCH (e:Entity)-[:INSTANCE_OF]->(:Class {name: $class_name})
WHERE e.norm_name = $norm_name OR $norm_name IN coalesce(e.norm_aliases, [])
RETURN e.id AS id, e.name AS name, e.norm_name AS norm_name
ORDER BY e.created_at, e.id
LIMIT 1
"""

_CREATE_ENTITY = """
MATCH (c:Class {name: $class_name})
CREATE (e:Entity {id: $id, name: $name, norm_name: $norm_name, aliases: $aliases,
                  norm_aliases: $norm_aliases, status: 'active',
                  created_at: $now, updated_at: $now})
SET e += $props
CREATE (e)-[:INSTANCE_OF]->(c)
"""

_UPDATE_ENTITY = """
MATCH (e:Entity {id: $id})
SET e.aliases = coalesce(e.aliases, [])
                + [a IN $aliases WHERE NOT a IN coalesce(e.aliases, [])],
    e.norm_aliases = coalesce(e.norm_aliases, [])
                     + [a IN $norm_aliases WHERE NOT a IN coalesce(e.norm_aliases, [])],
    e.updated_at = $now
SET e += $props
"""

_FULLTEXT_CANDIDATES = """
CALL db.index.fulltext.queryNodes($index, $query) YIELD node, score
RETURN node.id AS id, score
ORDER BY score DESC
LIMIT $fetch
"""

_LINK_POSSIBLY_SAME = """
MATCH (e:Entity {id: $id}), (other:Entity {id: $other_id})
WHERE NOT (other)-[:POSSIBLY_SAME_AS]->(e)
MERGE (e)-[r:POSSIBLY_SAME_AS]->(other)
SET r.score = $score
"""

_MERGE_RELATION = """
MATCH (s:Entity {id: $subject_id}), (o:Entity {id: $object_id})
CALL apoc.merge.relationship(s, $type, {}, {}, o, {}) YIELD rel
RETURN elementId(rel) AS rel_id,
       rel.count IS NULL AS created,
       $source_id IN coalesce(rel.sources, []) AS seen
"""

_UPDATE_RELATION = """
MATCH ()-[rel]->() WHERE elementId(rel) = $rel_id
SET rel.count = coalesce(rel.count, 0) + $increment,
    rel.confidence = CASE WHEN rel.confidence IS NULL OR rel.confidence < $confidence
                          THEN $confidence ELSE rel.confidence END,
    rel.asserted_by = coalesce(rel.asserted_by, [])
                      + [x IN [$asserted_by] WHERE NOT x IN coalesce(rel.asserted_by, [])],
    rel.sources = coalesce(rel.sources, [])
                  + [x IN [$source_id] WHERE NOT x IN coalesce(rel.sources, [])],
    rel.first_seen = CASE WHEN rel.first_seen IS NULL OR $ts < rel.first_seen
                          THEN $ts ELSE rel.first_seen END,
    rel.last_seen = CASE WHEN rel.last_seen IS NULL OR $ts > rel.last_seen
                         THEN $ts ELSE rel.last_seen END
"""

_MERGE_SOURCE = """
MERGE (src:Source {id: $source_id})
ON CREATE SET src.session_id = $session_id, src.turn = $turn, src.ts = $ts
WITH src
UNWIND $entity_ids AS entity_id
MATCH (e:Entity {id: entity_id})
MERGE (src)-[:MENTIONS]->(e)
"""

_CLASS_VOCABULARY = """
MATCH (n:Class) WHERE n.status = 'active'
RETURN n.name AS name, coalesce(n.description, '') AS description,
       coalesce(n.usage_count, 0) AS usage_count
ORDER BY usage_count DESC, name ASC
LIMIT $limit
"""

_RELATION_TYPE_VOCABULARY = """
MATCH (n:RelationType) WHERE n.status = 'active'
RETURN n.name AS name, coalesce(n.description, '') AS description,
       coalesce(n.usage_count, 0) AS usage_count
ORDER BY usage_count DESC, name ASC
LIMIT $limit
"""


class KnowledgeStoreError(Exception):
    """A store call failed. The message holds only metadata, never conversation content."""


@dataclass(frozen=True)
class KnowledgeSettings:
    uri: str
    username: str
    password: str = field(repr=False)
    database: str
    timeout_s: float


def knowledge_settings(config: AgentConfig) -> KnowledgeSettings | None:
    """Store settings from the shared NEO4J_* connection; None when NEO4J_URI is unset."""
    if config.neo4j_uri is None:
        return None
    return KnowledgeSettings(
        uri=config.neo4j_uri,
        username=config.neo4j_username,
        password=config.neo4j_password,
        database=config.knowledge_database,
        timeout_s=config.graph_query_timeout_s,
    )


@dataclass(frozen=True)
class TurnSource:
    """Provenance for one upsert: the session turn the extraction came from."""

    session_id: str
    turn: int
    ts: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if isinstance(self.turn, bool) or not isinstance(self.turn, int) or self.turn < 0:
            raise ValueError(f"turn must be a non-negative integer, got {self.turn!r}")
        if not isinstance(self.ts, datetime) or self.ts.utcoffset() is None:
            raise ValueError("ts must be a timezone-aware datetime")

    @property
    def id(self) -> str:
        return f"{self.session_id}:{self.turn}"


@dataclass(frozen=True)
class UpsertResult:
    entities_created: int = 0
    entities_reused: int = 0
    relations_created: int = 0
    relations_updated: int = 0
    relations_skipped: int = 0
    classes_created: int = 0
    relation_types_created: int = 0


@dataclass
class _Counts:
    entities_created: int = 0
    entities_reused: int = 0
    relations_created: int = 0
    relations_updated: int = 0
    relations_skipped: int = 0


@dataclass
class _RelationTypeItem:
    name: str
    description: str
    domain: list[str] = field(default_factory=list)
    range: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Plan:
    """What one upsert writes, derived from the extraction before any I/O."""

    classes: list[dict[str, str]]
    property_keys: list[str]
    subclasses: list[ExtractedSubclass]
    relations: list[ExtractedRelation]
    relations_skipped: int


def _plan(extraction: Extraction) -> _Plan:
    classes: dict[str, str] = {}
    for entity in extraction.entities:
        if not classes.get(entity.class_name):
            classes[entity.class_name] = entity.class_description
    subclasses = [pair for pair in extraction.subclasses if pair.subclass != pair.superclass]
    for pair in subclasses:
        classes.setdefault(pair.subclass, "")
        classes.setdefault(pair.superclass, "")
    refs = {entity.ref for entity in extraction.entities}
    relations = [
        relation
        for relation in extraction.relations
        if relation.subject_ref in refs
        and relation.object_ref in refs
        and relation.subject_ref != relation.object_ref
        and RELATION_TYPE_RE.fullmatch(relation.predicate)
        and relation.predicate not in RESERVED_RELATION_TYPES
    ]
    property_keys = list(
        dict.fromkeys(key for entity in extraction.entities for key in entity.properties)
    )
    return _Plan(
        classes=[{"name": name, "description": desc} for name, desc in classes.items()],
        property_keys=property_keys,
        subclasses=subclasses,
        relations=relations,
        relations_skipped=len(extraction.relations) - len(relations),
    )


def _relation_types(
    relations: list[ExtractedRelation], entities: tuple[ExtractedEntity, ...]
) -> list[dict[str, Any]]:
    """RelationType items (first non-empty description, observed domain / range classes)."""
    class_of = {entity.ref: entity.class_name for entity in entities}
    items: dict[str, _RelationTypeItem] = {}
    for relation in relations:
        item = items.setdefault(relation.predicate, _RelationTypeItem(relation.predicate, ""))
        if not item.description:
            item.description = relation.predicate_description
        if class_of[relation.subject_ref] not in item.domain:
            item.domain.append(class_of[relation.subject_ref])
        if class_of[relation.object_ref] not in item.range:
            item.range.append(class_of[relation.object_ref])
    return [
        {"name": t.name, "description": t.description, "domain": t.domain, "range": t.range}
        for t in items.values()
    ]


def _props(entity: ExtractedEntity) -> dict[str, Any]:
    return {f"{PROPERTY_PREFIX}{key}": value for key, value in entity.properties.items()}


def _norm_aliases(aliases: list[str], own_norm_name: str) -> list[str]:
    norms = (normalize_entity_name(alias) for alias in aliases)
    return list(dict.fromkeys(n for n in norms if n and n != own_norm_name))


def _describe(exc: BaseException) -> str:
    code = getattr(exc, "code", None) if isinstance(exc, Neo4jError) else None
    return f"{type(exc).__name__}, {code}" if code else type(exc).__name__


def _is_unavailable(exc: BaseException) -> bool:
    if isinstance(exc, _UNAVAILABLE_ERRORS):
        return True
    return isinstance(exc, Neo4jError) and exc.code == _DATABASE_NOT_FOUND


def connect_driver(settings: KnowledgeSettings) -> Driver:
    """Open a driver and verify the server is reachable with these credentials."""
    driver = GraphDatabase.driver(
        settings.uri,
        auth=(settings.username, settings.password),
        max_transaction_retry_time=settings.timeout_s,
        connection_timeout=settings.timeout_s,
        connection_acquisition_timeout=settings.timeout_s,
    )
    try:
        driver.verify_connectivity()
    except Exception:
        driver.close()
        raise
    return driver


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return uuid.uuid4().hex


class KnowledgeStore:
    """Lazily connected writer/reader for the knowledge database. Blocking calls run in a thread."""

    def __init__(
        self,
        settings: KnowledgeSettings,
        *,
        connect: Callable[[KnowledgeSettings], Driver] = connect_driver,
        clock: Callable[[], datetime] = _utc_now,
        new_id: Callable[[], str] = _new_id,
    ) -> None:
        self.settings = settings
        self._connect = connect
        self._clock = clock
        self._new_id = new_id
        self._driver: Driver | None = None
        self._schema_ready = False
        self._lock = threading.Lock()
        self._schema_lock = threading.Lock()

    async def ensure_schema(self) -> None:
        """Create constraints and indexes (idempotent); runs once per store until it succeeds."""
        await asyncio.to_thread(self._guarded, self._ensure_schema)

    async def upsert(self, extraction: Extraction, source: TurnSource) -> UpsertResult:
        """Write one extraction in one transaction. An empty extraction doesn't connect."""
        if extraction.is_empty:
            return UpsertResult()
        result: UpsertResult = await asyncio.to_thread(
            self._guarded, self._upsert, extraction, source
        )
        return result

    async def vocabulary(self, limit: int) -> tuple[list[VocabularyEntry], list[VocabularyEntry]]:
        """Active classes and relation types, most used first, at most `limit` of each."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        vocabulary: tuple[list[VocabularyEntry], list[VocabularyEntry]] = await asyncio.to_thread(
            self._guarded, self._vocabulary, limit
        )
        return vocabulary

    async def close(self) -> None:
        await asyncio.to_thread(self._reset)

    def _guarded(self, call: Callable[..., Any], *args: Any) -> Any:
        """Run a blocking call; every failure becomes a KnowledgeStoreError without content."""
        try:
            return call(*args)
        except KnowledgeStoreError:
            raise
        except Exception as exc:
            if _is_unavailable(exc):
                self._reset()
                raise KnowledgeStoreError(f"{UNAVAILABLE_MESSAGE} ({_describe(exc)})") from exc
            raise KnowledgeStoreError(
                f"knowledge store operation failed ({_describe(exc)})"
            ) from exc

    def _driver_or_connect(self) -> Driver:
        with self._lock:
            if self._driver is None:
                try:
                    self._driver = self._connect(self.settings)
                except Exception as exc:  # any connect failure; retried on the next call
                    raise KnowledgeStoreError(
                        f"{UNAVAILABLE_MESSAGE} ({type(exc).__name__})"
                    ) from exc
            return self._driver

    def _reset(self) -> None:
        """Drop the driver (and the schema flag) so the next call reconnects."""
        with self._lock:
            driver, self._driver = self._driver, None
            self._schema_ready = False
        if driver is not None:
            # Closing a broken driver must not mask the original error.
            with contextlib.suppress(Exception):
                driver.close()

    def _ensure_schema(self) -> None:
        with self._schema_lock:
            if self._schema_ready:
                return
            driver = self._driver_or_connect()
            timeout = self.settings.timeout_s
            with driver.session(
                database=self.settings.database, default_access_mode=WRITE_ACCESS
            ) as session:
                try:
                    session.run(Query(_APOC_CHECK, timeout=timeout)).consume()
                except Neo4jError as exc:
                    if _is_unavailable(exc):
                        raise
                    raise KnowledgeStoreError(
                        f"knowledge store needs APOC: apoc.version() failed ({_describe(exc)})"
                    ) from exc
                for statement in _SCHEMA_STATEMENTS:
                    session.run(Query(statement, timeout=timeout)).consume()
                session.run(
                    Query(_AWAIT_INDEXES, timeout=timeout),
                    {"timeout": max(1, round(timeout))},
                ).consume()
            self._schema_ready = True

    def _upsert(self, extraction: Extraction, source: TurnSource) -> UpsertResult:
        self._ensure_schema()
        plan = _plan(extraction)
        now = self._clock()

        def work(tx: ManagedTransaction) -> UpsertResult:
            return self._write(tx, extraction, plan, source, now)

        driver = self._driver_or_connect()
        with driver.session(
            database=self.settings.database, default_access_mode=WRITE_ACCESS
        ) as session:
            result: UpsertResult = session.execute_write(
                unit_of_work(timeout=self.settings.timeout_s)(work)
            )
            return result

    def _write(
        self,
        tx: ManagedTransaction,
        extraction: Extraction,
        plan: _Plan,
        source: TurnSource,
        now: datetime,
    ) -> UpsertResult:
        # Runs inside execute_write, which may retry it: keep all state local.
        classes_created = self._merge_ontology(tx, plan.classes, _MERGE_CLASSES, now)
        if plan.property_keys:
            tx.run(_MERGE_PROPERTY_KEYS, {"names": plan.property_keys, "now": now}).consume()
        self._merge_subclasses(tx, plan.subclasses)
        counts = _Counts(relations_skipped=plan.relations_skipped)
        ids = self._resolve_entities(tx, extraction.entities, now, counts)
        # Two refs that resolve to the same stored entity would form a self-loop: skip those.
        relations = [r for r in plan.relations if ids[r.subject_ref] != ids[r.object_ref]]
        counts.relations_skipped += len(plan.relations) - len(relations)
        types_created = self._merge_ontology(
            tx, _relation_types(relations, extraction.entities), _MERGE_RELATION_TYPES, now
        )
        for relation in relations:
            self._merge_relation(tx, relation, ids, source, counts)
        tx.run(
            _MERGE_SOURCE,
            {
                "source_id": source.id,
                "session_id": source.session_id,
                "turn": source.turn,
                "ts": source.ts,
                "entity_ids": list(dict.fromkeys(ids.values())),
            },
        ).consume()
        return UpsertResult(
            entities_created=counts.entities_created,
            entities_reused=counts.entities_reused,
            relations_created=counts.relations_created,
            relations_updated=counts.relations_updated,
            relations_skipped=counts.relations_skipped,
            classes_created=classes_created,
            relation_types_created=types_created,
        )

    @staticmethod
    def _merge_ontology(
        tx: ManagedTransaction, items: list[Any], statement: str, now: datetime
    ) -> int:
        if not items:
            return 0
        rows = tx.run(statement, {"items": items, "now": now}).data()
        return sum(1 for row in rows if row.get("created"))

    @staticmethod
    def _merge_subclasses(tx: ManagedTransaction, subclasses: list[ExtractedSubclass]) -> None:
        linked: set[tuple[str, str]] = set()
        for pair in subclasses:
            key = (pair.subclass, pair.superclass)
            if (pair.superclass, pair.subclass) in linked:
                continue
            params = {"sub": pair.subclass, "super": pair.superclass}
            rows = tx.run(_SUBCLASS_REVERSE_EXISTS, params).data()
            if rows and rows[0].get("n"):
                continue
            tx.run(_MERGE_SUBCLASS, params).consume()
            linked.add(key)

    def _resolve_entities(
        self,
        tx: ManagedTransaction,
        entities: tuple[ExtractedEntity, ...],
        now: datetime,
        counts: _Counts,
    ) -> dict[str, str]:
        """Reuse or create each entity; returns ref -> entity id."""
        ids: dict[str, str] = {}
        for entity in entities:
            rows = tx.run(
                _RESOLVE_ENTITY, {"class_name": entity.class_name, "norm_name": entity.norm_name}
            ).data()
            if rows:
                ids[entity.ref] = self._update_entity(tx, entity, rows[0], now)
                counts.entities_reused += 1
            else:
                ids[entity.ref] = self._create_entity(tx, entity, now)
                counts.entities_created += 1
        return ids

    @staticmethod
    def _update_entity(
        tx: ManagedTransaction, entity: ExtractedEntity, match: dict[str, Any], now: datetime
    ) -> str:
        entity_id = str(match["id"])
        aliases = list(entity.aliases)
        if entity.name != match.get("name"):
            aliases.insert(0, entity.name)
        aliases = list(dict.fromkeys(aliases))
        tx.run(
            _UPDATE_ENTITY,
            {
                "id": entity_id,
                "aliases": aliases,
                "norm_aliases": _norm_aliases(aliases, str(match.get("norm_name") or "")),
                "props": _props(entity),
                "now": now,
            },
        ).consume()
        return entity_id

    def _create_entity(self, tx: ManagedTransaction, entity: ExtractedEntity, now: datetime) -> str:
        entity_id = self._new_id()
        aliases = list(dict.fromkeys(entity.aliases))
        tx.run(
            _CREATE_ENTITY,
            {
                "class_name": entity.class_name,
                "id": entity_id,
                "name": entity.name,
                "norm_name": entity.norm_name,
                "aliases": aliases,
                "norm_aliases": _norm_aliases(aliases, entity.norm_name),
                "props": _props(entity),
                "now": now,
            },
        ).consume()
        self._link_possible_matches(tx, entity_id, entity)
        return entity_id

    @staticmethod
    def _link_possible_matches(
        tx: ManagedTransaction, entity_id: str, entity: ExtractedEntity
    ) -> None:
        # norm words are letters/digits only and lower case, so they carry no Lucene syntax.
        query = normalize_entity_name(entity.norm_name)
        if not query:
            return
        rows = tx.run(
            _FULLTEXT_CANDIDATES,
            {"index": FULLTEXT_INDEX, "query": query, "fetch": POSSIBLE_MATCH_LIMIT + 1},
        ).data()
        hits = [
            (str(row["id"]), float(row["score"]))
            for row in rows
            if row.get("id") != entity_id and float(row["score"]) >= POSSIBLE_MATCH_MIN_SCORE
        ]
        for other_id, score in hits[:POSSIBLE_MATCH_LIMIT]:
            tx.run(
                _LINK_POSSIBLY_SAME, {"id": entity_id, "other_id": other_id, "score": score}
            ).consume()

    @staticmethod
    def _merge_relation(
        tx: ManagedTransaction,
        relation: ExtractedRelation,
        ids: dict[str, str],
        source: TurnSource,
        counts: _Counts,
    ) -> None:
        rows = tx.run(
            _MERGE_RELATION,
            {
                "subject_id": ids[relation.subject_ref],
                "object_id": ids[relation.object_ref],
                "type": relation.predicate,
                "source_id": source.id,
            },
        ).data()
        if not rows:
            return
        row = rows[0]
        tx.run(
            _UPDATE_RELATION,
            {
                "rel_id": row["rel_id"],
                "increment": 0 if row.get("seen") else 1,
                "confidence": relation.confidence,
                "asserted_by": relation.asserted_by,
                "source_id": source.id,
                "ts": source.ts,
            },
        ).consume()
        if row.get("created"):
            counts.relations_created += 1
        else:
            counts.relations_updated += 1

    def _vocabulary(self, limit: int) -> tuple[list[VocabularyEntry], list[VocabularyEntry]]:
        def work(
            tx: ManagedTransaction,
        ) -> tuple[list[VocabularyEntry], list[VocabularyEntry]]:
            return (
                _entries(tx.run(_CLASS_VOCABULARY, {"limit": limit}).data()),
                _entries(tx.run(_RELATION_TYPE_VOCABULARY, {"limit": limit}).data()),
            )

        driver = self._driver_or_connect()
        with driver.session(
            database=self.settings.database, default_access_mode=READ_ACCESS
        ) as session:
            vocabulary: tuple[list[VocabularyEntry], list[VocabularyEntry]] = session.execute_read(
                unit_of_work(timeout=self.settings.timeout_s)(work)
            )
            return vocabulary


def _entries(rows: list[dict[str, Any]]) -> list[VocabularyEntry]:
    return [
        VocabularyEntry(
            name=str(row["name"]),
            description=str(row.get("description") or ""),
            usage_count=int(row.get("usage_count") or 0),
        )
        for row in rows
    ]


@functools.cache
def shared_store(settings: KnowledgeSettings) -> KnowledgeStore:
    """One store (one driver pool) per process and settings."""
    return KnowledgeStore(settings)
