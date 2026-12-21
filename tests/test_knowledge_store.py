from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from neo4j import READ_ACCESS, WRITE_ACCESS, GraphDatabase
from neo4j.exceptions import (
    AuthError,
    ClientError,
    ConstraintError,
    Neo4jError,
    ServiceUnavailable,
    TransientError,
)

from knowledge_fakes import SETTINGS, SOURCE, T0, Connector, FakeDriver, fake_store
from streaming_agent.config import AgentConfig
from streaming_agent.knowledge import store
from streaming_agent.knowledge.model import (
    ExtractedEntity,
    ExtractedRelation,
    ExtractedSubclass,
    Extraction,
    VocabularyEntry,
)
from streaming_agent.knowledge.store import (
    KnowledgeSettings,
    KnowledgeStoreError,
    TurnSource,
    UpsertResult,
)

CLASSES = "MERGE (c:Class"
RELATION_TYPES = "MERGE (t:RelationType"
PROPERTY_KEYS = "MERGE (p:PropertyKey"
SUBCLASS_REVERSE = "back:SUBCLASS_OF"
SUBCLASS_MERGE = "MERGE (sub)-[:SUBCLASS_OF]->(sup)"
RESOLVE = "e.norm_name = $norm_name"
CREATE_ENTITY = "CREATE (e:Entity"
UPDATE_ENTITY = "SET e.aliases"
FULLTEXT = "db.index.fulltext.queryNodes"
LINK_SAME = "MERGE (e)-[r:POSSIBLY_SAME_AS]->(other)"
MERGE_RELATION = "apoc.merge.relationship"
UPDATE_RELATION = "elementId(rel) = $rel_id"
SOURCE_MERGE = "MERGE (src:Source"
RESERVED = {"id", "name", "norm_name", "aliases", "norm_aliases", "status", "created_at"}


def entity(
    ref: str,
    name: str,
    norm_name: str,
    class_name: str = "Company",
    *,
    class_description: str = "",
    aliases: tuple[str, ...] = (),
    properties: dict[str, Any] | None = None,
) -> ExtractedEntity:
    return ExtractedEntity(
        ref=ref,
        name=name,
        norm_name=norm_name,
        class_name=class_name,
        class_description=class_description,
        aliases=aliases,
        properties=properties or {},
    )


def relation(
    predicate: str = "WORKS_AT",
    *,
    subject: str = "p",
    obj: str = "c",
    confidence: float = 0.8,
    asserted_by: Any = "user",
    description: str = "",
) -> ExtractedRelation:
    return ExtractedRelation(
        subject_ref=subject,
        predicate=predicate,
        object_ref=obj,
        asserted_by=asserted_by,
        confidence=confidence,
        predicate_description=description,
    )


ALICE = entity("p", "Alice", "alice", "Person", class_description="A human being.")
ACME = entity("c", "Acme Inc", "acme inc", "Company", class_description="A business.")
EMPLOYMENT = Extraction(entities=(ALICE, ACME), relations=(relation(description="Employed by."),))


def created(names: list[str]) -> Any:
    """Responder for the class / relation-type MERGE: the given names are new."""
    return lambda params: [
        {"name": item["name"], "created": item["name"] in names} for item in params["items"]
    ]


async def _upsert(
    driver: FakeDriver, extraction: Extraction, source: TurnSource = SOURCE
) -> UpsertResult:
    return await fake_store(driver).upsert(extraction, source)


def _texts(driver: FakeDriver) -> str:
    return "\n".join(call.query for call in driver.calls)


# ---- settings / TurnSource ------------------------------------------------------------


def test_knowledge_settings_none_without_neo4j_uri() -> None:
    assert store.knowledge_settings(AgentConfig()) is None


def test_knowledge_settings_from_config() -> None:
    config = AgentConfig(
        neo4j_uri="neo4j://graph:7687",
        neo4j_username="writer",
        neo4j_password="pw",
        knowledge_database="ontology",
        graph_query_timeout_s=4.0,
    )
    assert store.knowledge_settings(config) == KnowledgeSettings(
        uri="neo4j://graph:7687",
        username="writer",
        password="pw",
        database="ontology",
        timeout_s=4.0,
    )


def test_knowledge_settings_password_not_in_repr() -> None:
    assert "s3cret" not in repr(SETTINGS)


def test_turn_source_id_combines_session_and_turn() -> None:
    assert SOURCE.id == "sess-1:3"


@pytest.mark.parametrize(
    ("session_id", "turn", "ts"),
    [
        ("", 1, T0),
        ("   ", 1, T0),
        ("s", -1, T0),
        ("s", True, T0),
        ("s", 1.0, T0),
        ("s", 1, datetime(2026, 1, 1)),  # naive
        ("s", 1, "2026-01-01T00:00:00Z"),
    ],
)
def test_turn_source_rejects_invalid_input(session_id: Any, turn: Any, ts: Any) -> None:
    with pytest.raises(ValueError):
        TurnSource(session_id=session_id, turn=turn, ts=ts)


def test_shared_store_is_cached_per_settings() -> None:
    other = KnowledgeSettings(uri="bolt://x", username="u", password="p", database="k", timeout_s=1)
    assert store.shared_store(SETTINGS) is store.shared_store(SETTINGS)
    assert store.shared_store(SETTINGS) is not store.shared_store(other)


def test_connect_driver_verifies_connectivity(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = FakeDriver()
    verified: list[bool] = []
    driver.verify_connectivity = lambda: verified.append(True)
    seen: dict[str, Any] = {}

    def fake_driver(uri: str, **kwargs: Any) -> FakeDriver:
        seen.update(uri=uri, **kwargs)
        return driver

    monkeypatch.setattr(GraphDatabase, "driver", fake_driver)
    assert store.connect_driver(SETTINGS) is driver
    assert verified == [True]
    assert seen == {
        "uri": "bolt://graph:7687",
        "auth": ("writer", "s3cret"),
        "max_transaction_retry_time": 7.5,
        "connection_timeout": 7.5,
        "connection_acquisition_timeout": 7.5,
    }


def test_connect_driver_closes_driver_when_verify_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = FakeDriver()

    def fail() -> None:
        raise ServiceUnavailable("down")

    driver.verify_connectivity = fail
    monkeypatch.setattr(GraphDatabase, "driver", lambda uri, **kwargs: driver)
    with pytest.raises(ServiceUnavailable):
        store.connect_driver(SETTINGS)
    assert driver.closed


# ---- AC1: ensure_schema -----------------------------------------------------------------


async def test_ensure_schema_creates_constraints_and_fulltext_index() -> None:
    driver = FakeDriver()
    await fake_store(driver).ensure_schema()
    queries = [call.query for call in driver.calls]
    assert queries[0] == "RETURN apoc.version() AS version"
    for label, prop in [
        ("Class", "name"),
        ("RelationType", "name"),
        ("PropertyKey", "name"),
        ("Entity", "id"),
        ("Source", "id"),
    ]:
        assert any(
            f"IF NOT EXISTS FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE" in q for q in queries
        )
    assert any(
        "CREATE FULLTEXT INDEX knowledge_entity_names IF NOT EXISTS "
        "FOR (n:Entity) ON EACH [n.name, n.aliases]" in q
        for q in queries
    )
    assert all("IF NOT EXISTS" in q for q in queries if q.startswith("CREATE"))
    assert queries[-1] == "CALL db.awaitIndexes($timeout)"
    assert driver.calls[-1].params == {"timeout": 8}
    assert {call.database for call in driver.calls} == {"knowledge"}
    assert {call.access_mode for call in driver.calls} == {WRITE_ACCESS}
    assert {call.timeout for call in driver.calls} == {7.5}


async def test_ensure_schema_runs_once_per_store() -> None:
    driver = FakeDriver()
    knowledge = fake_store(driver)
    await knowledge.ensure_schema()
    count = len(driver.calls)
    await knowledge.ensure_schema()
    assert len(driver.calls) == count


async def test_ensure_schema_is_retried_after_failure() -> None:
    driver = FakeDriver().respond("CREATE CONSTRAINT knowledge_entity_id", ClientError("boom"))
    knowledge = fake_store(driver)
    with pytest.raises(KnowledgeStoreError):
        await knowledge.ensure_schema()
    driver.responses.clear()
    await knowledge.ensure_schema()
    assert driver.calls[-1].query == "CALL db.awaitIndexes($timeout)"


async def test_missing_apoc_raises_store_error() -> None:
    driver = FakeDriver().respond("apoc.version", ClientError("Unknown function 'apoc.version'"))
    with pytest.raises(KnowledgeStoreError, match="needs APOC"):
        await fake_store(driver).ensure_schema()
    assert len(driver.calls) == 1


async def test_upsert_ensures_schema_before_first_write() -> None:
    driver = FakeDriver()
    knowledge = fake_store(driver)
    await knowledge.upsert(EMPLOYMENT, SOURCE)
    first_tx = next(i for i, call in enumerate(driver.calls) if call.tx is not None)
    assert driver.calls[0].query.startswith("RETURN apoc.version()")
    assert all(call.tx is None for call in driver.calls[:first_tx])
    count = len(driver.calls)
    await knowledge.upsert(EMPLOYMENT, SOURCE)
    assert not any("apoc.version" in call.query for call in driver.calls[count:])


# ---- AC2 / AC3: ontology nodes -----------------------------------------------------------


async def test_new_classes_relation_types_and_property_keys_are_merged_active() -> None:
    driver = FakeDriver()
    company = entity("c", "Acme", "acme", properties={"founded_year": 1999, "hq": "Berlin"})
    await _upsert(driver, Extraction(entities=(ALICE, company), relations=(relation(),)))
    (classes,) = driver.queries(CLASSES)
    assert "ON CREATE SET c.status = 'active'" in classes.query
    assert "c.usage_count = coalesce(c.usage_count, 0) + 1" in classes.query
    (keys,) = driver.queries(PROPERTY_KEYS)
    assert keys.params["names"] == ["founded_year", "hq"]
    assert "ON CREATE SET p.status = 'active'" in keys.query
    (types,) = driver.queries(RELATION_TYPES)
    assert "ON CREATE SET t.status = 'active'" in types.query
    assert types.params["items"] == [
        {"name": "WORKS_AT", "description": "", "domain": ["Person"], "range": ["Company"]}
    ]


async def test_class_description_is_first_non_empty_in_extraction() -> None:
    driver = FakeDriver()
    extraction = Extraction(
        entities=(
            entity("a", "Acme", "acme"),
            entity("b", "Globex", "globex", class_description="A business."),
            entity("c", "Initech", "initech", class_description="Other text."),
        )
    )
    await _upsert(driver, extraction)
    (classes,) = driver.queries(CLASSES)
    assert classes.params["items"] == [{"name": "Company", "description": "A business."}]


async def test_existing_non_empty_description_is_never_overwritten() -> None:
    driver = FakeDriver()
    await _upsert(driver, EMPLOYMENT)
    for marker, var in [(CLASSES, "c"), (RELATION_TYPES, "t")]:
        (call,) = driver.queries(marker)
        assert (
            f"{var}.description = CASE WHEN coalesce({var}.description, '') = ''\n"
            f"                         THEN item.description ELSE {var}.description END"
        ) in call.query


async def test_usage_count_increments_once_per_upsert() -> None:
    driver = FakeDriver()
    extraction = Extraction(entities=(entity("a", "Acme", "acme"), entity("b", "Globex", "globex")))
    await _upsert(driver, extraction)
    (classes,) = driver.queries(CLASSES)
    assert classes.params["items"] == [{"name": "Company", "description": ""}]


async def test_new_ontology_nodes_are_counted_only_when_created() -> None:
    driver = (
        FakeDriver()
        .respond(CLASSES, created(["Person"]))
        .respond(RELATION_TYPES, created(["WORKS_AT"]))
    )
    result = await _upsert(driver, EMPLOYMENT)
    assert result.classes_created == 1
    assert result.relation_types_created == 1
    driver = FakeDriver().respond(CLASSES, created([])).respond(RELATION_TYPES, created([]))
    result = await _upsert(driver, EMPLOYMENT)
    assert (result.classes_created, result.relation_types_created) == (0, 0)


async def test_relation_type_domain_and_range_hold_observed_classes_once() -> None:
    driver = FakeDriver()
    bob = entity("b", "Bob", "bob", "Person")
    shop = entity("s", "Corner Shop", "corner shop", "RetailStore")
    extraction = Extraction(
        entities=(ALICE, bob, ACME, shop),
        relations=(
            relation(subject="p", obj="c"),
            relation(subject="b", obj="c"),
            relation(subject="b", obj="s"),
        ),
    )
    await _upsert(driver, extraction)
    (types,) = driver.queries(RELATION_TYPES)
    assert types.params["items"][0]["domain"] == ["Person"]
    assert types.params["items"][0]["range"] == ["Company", "RetailStore"]


async def test_domain_and_range_are_merged_without_duplicates() -> None:
    driver = FakeDriver()
    await _upsert(driver, EMPLOYMENT)
    (types,) = driver.queries(RELATION_TYPES)
    assert "[x IN item.domain WHERE NOT x IN coalesce(t.domain, [])]" in types.query
    assert "[x IN item.range WHERE NOT x IN coalesce(t.range, [])]" in types.query


# ---- AC4: SUBCLASS_OF -------------------------------------------------------------------


async def test_subclass_pair_is_merged_and_its_classes_counted() -> None:
    driver = FakeDriver()
    await _upsert(driver, Extraction(subclasses=(ExtractedSubclass("Laptop", "Product"),)))
    (classes,) = driver.queries(CLASSES)
    assert [item["name"] for item in classes.params["items"]] == ["Laptop", "Product"]
    (merge,) = driver.queries(SUBCLASS_MERGE)
    assert merge.params == {"sub": "Laptop", "super": "Product"}


async def test_reverse_subclass_pair_is_skipped() -> None:
    driver = FakeDriver().respond(SUBCLASS_REVERSE, [{"n": 1}])
    await _upsert(driver, Extraction(subclasses=(ExtractedSubclass("Product", "Laptop"),)))
    (check,) = driver.queries(SUBCLASS_REVERSE)
    assert check.params == {"sub": "Product", "super": "Laptop"}
    assert driver.queries(SUBCLASS_MERGE) == []


async def test_reverse_pair_in_same_extraction_is_skipped() -> None:
    driver = FakeDriver()
    pairs = (ExtractedSubclass("Laptop", "Product"), ExtractedSubclass("Product", "Laptop"))
    await _upsert(driver, Extraction(subclasses=pairs))
    assert [call.params for call in driver.queries(SUBCLASS_MERGE)] == [
        {"sub": "Laptop", "super": "Product"}
    ]


# ---- AC5 / AC6: entity resolution ---------------------------------------------------------


async def test_entity_matching_norm_name_in_same_class_is_reused() -> None:
    existing = {"id": "acme-1", "name": "The Acme, Inc.", "norm_name": "acme inc"}
    driver = FakeDriver().respond(RESOLVE, [existing])
    result = await _upsert(driver, Extraction(entities=(ACME,)))
    (resolve,) = driver.queries(RESOLVE)
    assert resolve.params == {"class_name": "Company", "norm_name": "acme inc"}
    assert "(e:Entity)-[:INSTANCE_OF]->(:Class {name: $class_name})" in resolve.query
    assert driver.queries(CREATE_ENTITY) == []
    (update,) = driver.queries(UPDATE_ENTITY)
    assert update.params["id"] == "acme-1"
    assert (result.entities_reused, result.entities_created) == (1, 0)


async def test_same_name_in_different_class_creates_new_entity() -> None:
    driver = FakeDriver().respond(
        RESOLVE,
        lambda p: [{"id": "acme-1", "name": "Acme Inc"}] if p["class_name"] == "Company" else [],
    )
    person = entity("x", "Acme Inc", "acme inc", "Person")
    result = await _upsert(driver, Extraction(entities=(person,)))
    (create,) = driver.queries(CREATE_ENTITY)
    assert create.params["class_name"] == "Person"
    assert create.params["id"] == "id-1"
    assert (result.entities_created, result.entities_reused) == (1, 0)


async def test_new_entity_is_created_active_with_instance_of() -> None:
    driver = FakeDriver()
    acme = entity("c", "Acme Inc", "acme inc", aliases=("ACME", "The Acme Co", "ACME"))
    await _upsert(driver, Extraction(entities=(acme,)))
    (create,) = driver.queries(CREATE_ENTITY)
    assert "status: 'active'" in create.query
    assert "CREATE (e)-[:INSTANCE_OF]->(c)" in create.query
    assert create.params["name"] == "Acme Inc"
    assert create.params["norm_name"] == "acme inc"
    assert create.params["aliases"] == ["ACME", "The Acme Co"]
    assert create.params["norm_aliases"] == ["acme", "acme co"]
    assert create.params["now"] == T0


async def test_resolution_matches_alias_and_picks_oldest() -> None:
    driver = FakeDriver()
    await _upsert(driver, Extraction(entities=(entity("c", "acme", "acme"),)))
    (resolve,) = driver.queries(RESOLVE)
    assert "OR $norm_name IN coalesce(e.norm_aliases, [])" in resolve.query
    assert "ORDER BY e.created_at, e.id" in resolve.query
    assert "LIMIT 1" in resolve.query


async def test_alias_match_reuses_entity() -> None:
    existing = {"id": "acme-1", "name": "Acme Corporation", "norm_name": "acme corporation"}
    driver = FakeDriver().respond(RESOLVE, [existing])
    result = await _upsert(driver, Extraction(entities=(entity("c", "acme", "acme"),)))
    (resolve,) = driver.queries(RESOLVE)
    assert resolve.params["norm_name"] == "acme"
    assert result.entities_reused == 1
    assert driver.queries(CREATE_ENTITY) == []


async def test_reused_entity_merges_aliases_and_keeps_reserved_fields() -> None:
    existing = {"id": "acme-1", "name": "The Acme, Inc.", "norm_name": "acme inc"}
    driver = FakeDriver().respond(RESOLVE, [existing])
    acme = entity("c", "Acme Inc", "acme inc", aliases=("ACME", "Acme Inc"))
    await _upsert(driver, Extraction(entities=(acme,)))
    (update,) = driver.queries(UPDATE_ENTITY)
    assert update.params["aliases"] == ["Acme Inc", "ACME"]
    assert update.params["norm_aliases"] == ["acme"]
    assert "[a IN $aliases WHERE NOT a IN coalesce(e.aliases, [])]" in update.query
    for reserved in ("e.name ", "e.norm_name", "e.id ", "e.created_at"):
        assert f"SET {reserved}" not in update.query
        assert f"    {reserved}=" not in update.query
    assert "e.updated_at = $now" in update.query


async def test_same_entity_name_in_new_class_is_not_added_as_alias() -> None:
    existing = {"id": "acme-1", "name": "Acme Inc", "norm_name": "acme inc"}
    driver = FakeDriver().respond(RESOLVE, [existing])
    await _upsert(driver, Extraction(entities=(ACME,)))
    (update,) = driver.queries(UPDATE_ENTITY)
    assert update.params["aliases"] == []


# ---- AC7: near matches -----------------------------------------------------------------


async def test_new_entity_with_fulltext_hit_gets_possibly_same_as_with_score() -> None:
    driver = FakeDriver().respond(FULLTEXT, [{"id": "acme-co", "score": 2.5}])
    person = entity("x", "Acme Inc", "acme inc", "Person")
    result = await _upsert(driver, Extraction(entities=(person,)))
    (fulltext,) = driver.queries(FULLTEXT)
    assert fulltext.params == {"index": "knowledge_entity_names", "query": "acme inc", "fetch": 4}
    (link,) = driver.queries(LINK_SAME)
    assert link.params == {"id": "id-1", "other_id": "acme-co", "score": 2.5}
    assert "WHERE NOT (other)-[:POSSIBLY_SAME_AS]->(e)" in link.query
    assert result.entities_created == 1
    assert driver.queries(UPDATE_ENTITY) == []


async def test_fulltext_hits_below_min_score_or_self_are_ignored() -> None:
    rows = [
        {"id": "id-1", "score": 9.0},
        {"id": "a", "score": 3.0},
        {"id": "b", "score": 0.49},
    ]
    driver = FakeDriver().respond(FULLTEXT, rows)
    await _upsert(driver, Extraction(entities=(ACME,)))
    assert [call.params["other_id"] for call in driver.queries(LINK_SAME)] == ["a"]


async def test_at_most_three_possible_matches_are_linked() -> None:
    rows = [{"id": f"x{i}", "score": 5.0 - i} for i in range(4)]
    driver = FakeDriver().respond(FULLTEXT, rows)
    await _upsert(driver, Extraction(entities=(ACME,)))
    assert [call.params["other_id"] for call in driver.queries(LINK_SAME)] == ["x0", "x1", "x2"]


async def test_reused_entity_skips_fulltext_lookup() -> None:
    driver = FakeDriver().respond(RESOLVE, [{"id": "acme-1", "name": "Acme Inc"}])
    await _upsert(driver, Extraction(entities=(ACME,)))
    assert driver.queries(FULLTEXT) == []


async def test_fulltext_query_uses_only_normalized_words() -> None:
    driver = FakeDriver()
    odd = entity("c", 'Acme: "AND" (OR)~*', 'acme: "AND" (OR)~*')
    await _upsert(driver, Extraction(entities=(odd,)))
    (fulltext,) = driver.queries(FULLTEXT)
    assert fulltext.params["query"] == "acme and or"


# ---- AC8: relations ---------------------------------------------------------------------


async def test_relation_is_merged_by_subject_type_and_object() -> None:
    driver = FakeDriver().respond(
        MERGE_RELATION, [{"rel_id": "r1", "created": True, "seen": False}]
    )
    result = await _upsert(driver, EMPLOYMENT)
    (merge,) = driver.queries(MERGE_RELATION)
    assert merge.params == {
        "subject_id": "id-1",
        "object_id": "id-2",
        "type": "WORKS_AT",
        "source_id": "sess-1:3",
    }
    assert "apoc.merge.relationship(s, $type, {}, {}, o, {})" in merge.query
    (update,) = driver.queries(UPDATE_RELATION)
    assert update.params == {
        "rel_id": "r1",
        "increment": 1,
        "confidence": 0.8,
        "asserted_by": "user",
        "source_id": "sess-1:3",
        "ts": T0,
    }
    assert (result.relations_created, result.relations_updated) == (1, 0)


async def test_relation_from_a_new_turn_counts_as_update() -> None:
    driver = FakeDriver().respond(
        MERGE_RELATION, [{"rel_id": "r1", "created": False, "seen": False}]
    )
    result = await _upsert(driver, EMPLOYMENT)
    (update,) = driver.queries(UPDATE_RELATION)
    assert update.params["increment"] == 1
    assert (result.relations_created, result.relations_updated) == (0, 1)


async def test_re_upserting_the_same_turn_does_not_increment_count() -> None:
    driver = FakeDriver().respond(
        MERGE_RELATION, [{"rel_id": "r1", "created": False, "seen": True}]
    )
    await _upsert(driver, EMPLOYMENT)
    (merge,) = driver.queries(MERGE_RELATION)
    assert "$source_id IN coalesce(rel.sources, []) AS seen" in merge.query
    (update,) = driver.queries(UPDATE_RELATION)
    assert update.params["increment"] == 0


async def test_relation_update_keeps_max_confidence_unions_and_seen_range() -> None:
    driver = FakeDriver().respond(
        MERGE_RELATION, [{"rel_id": "r1", "created": False, "seen": False}]
    )
    await _upsert(driver, EMPLOYMENT)
    (update,) = driver.queries(UPDATE_RELATION)
    query = update.query
    assert "rel.count = coalesce(rel.count, 0) + $increment" in query
    assert "rel.confidence IS NULL OR rel.confidence < $confidence" in query
    assert "[x IN [$asserted_by] WHERE NOT x IN coalesce(rel.asserted_by, [])]" in query
    assert "[x IN [$source_id] WHERE NOT x IN coalesce(rel.sources, [])]" in query
    assert "rel.first_seen IS NULL OR $ts < rel.first_seen" in query
    assert "rel.last_seen IS NULL OR $ts > rel.last_seen" in query


async def test_relation_missing_from_merge_result_is_not_counted() -> None:
    driver = FakeDriver()
    result = await _upsert(driver, EMPLOYMENT)
    assert driver.queries(UPDATE_RELATION) == []
    assert (result.relations_created, result.relations_updated) == (0, 0)


# ---- AC9: Source ------------------------------------------------------------------------


async def test_source_is_merged_by_session_and_turn() -> None:
    driver = FakeDriver()
    await _upsert(driver, EMPLOYMENT)
    (source,) = driver.queries(SOURCE_MERGE)
    assert "MERGE (src:Source {id: $source_id})" in source.query
    assert "ON CREATE SET src.session_id = $session_id, src.turn = $turn" in source.query
    assert source.params["source_id"] == "sess-1:3"
    assert (source.params["session_id"], source.params["turn"], source.params["ts"]) == (
        "sess-1",
        3,
        T0,
    )


async def test_source_mentions_every_touched_entity_once() -> None:
    driver = FakeDriver().respond(
        RESOLVE,
        lambda p: [{"id": "acme-1", "name": "Acme"}] if p["class_name"] == "Company" else [],
    )
    twice = entity("c2", "ACME", "acme")
    await _upsert(driver, Extraction(entities=(ALICE, ACME, twice)))
    (source,) = driver.queries(SOURCE_MERGE)
    assert source.params["entity_ids"] == ["id-1", "acme-1"]
    assert "MERGE (src)-[:MENTIONS]->(e)" in source.query


# ---- AC10: entity properties ------------------------------------------------------------


async def test_entity_properties_are_prefixed_and_never_touch_reserved_keys() -> None:
    props = {"name": "Evil", "id": "x", "norm_name": "y", "founded_year": 1999}
    driver = FakeDriver()
    await _upsert(driver, Extraction(entities=(entity("c", "Acme", "acme", properties=props),)))
    (create,) = driver.queries(CREATE_ENTITY)
    assert create.params["props"] == {
        "prop_name": "Evil",
        "prop_id": "x",
        "prop_norm_name": "y",
        "prop_founded_year": 1999,
    }
    assert not RESERVED & set(create.params["props"])
    assert create.params["name"] == "Acme"
    (keys,) = driver.queries(PROPERTY_KEYS)
    assert keys.params["names"] == ["name", "id", "norm_name", "founded_year"]


async def test_reused_entity_properties_are_prefixed() -> None:
    driver = FakeDriver().respond(RESOLVE, [{"id": "acme-1", "name": "Acme"}])
    acme = entity("c", "Acme", "acme", properties={"id": "x"})
    await _upsert(driver, Extraction(entities=(acme,)))
    (update,) = driver.queries(UPDATE_ENTITY)
    assert update.params["props"] == {"prop_id": "x"}


# ---- AC11: relation type re-check and parameters only -------------------------------------


async def test_invalid_relation_type_is_skipped_and_never_sent() -> None:
    bad = "WORKS_AT]->() DETACH DELETE n //"
    driver = FakeDriver()
    extraction = Extraction(entities=(ALICE, ACME), relations=(relation(bad), relation("FOUNDED")))
    result = await _upsert(driver, extraction)
    assert result.relations_skipped == 1
    assert bad not in _texts(driver)
    assert bad not in repr([call.params for call in driver.calls])
    assert [call.params["type"] for call in driver.queries(MERGE_RELATION)] == ["FOUNDED"]
    (types,) = driver.queries(RELATION_TYPES)
    assert [item["name"] for item in types.params["items"]] == ["FOUNDED"]


async def test_relation_with_unknown_ref_is_skipped() -> None:
    driver = FakeDriver()
    extraction = Extraction(entities=(ALICE,), relations=(relation(obj="missing"),))
    result = await _upsert(driver, extraction)
    assert result.relations_skipped == 1
    assert driver.queries(MERGE_RELATION) == []


async def test_all_llm_text_is_passed_as_parameters() -> None:
    marker = "ZZMARKER"
    driver = FakeDriver().respond(
        MERGE_RELATION, [{"rel_id": "r1", "created": True, "seen": False}]
    )
    person = entity(
        "p",
        f"{marker} name",
        f"{marker.lower()} name",
        "Person",
        class_description=f"{marker} class",
        aliases=(f"{marker} alias",),
        properties={"note": f"{marker} value"},
    )
    extraction = Extraction(
        entities=(person, ACME), relations=(relation(description=f"{marker} predicate"),)
    )
    await _upsert(driver, extraction)
    assert marker.lower() not in _texts(driver).lower()
    assert marker in repr([call.params for call in driver.calls])


# ---- AC12: one transaction ----------------------------------------------------------------


async def test_all_upsert_statements_share_one_write_transaction() -> None:
    driver = FakeDriver().respond(
        MERGE_RELATION, [{"rel_id": "r1", "created": True, "seen": False}]
    )
    await _upsert(driver, EMPLOYMENT)
    write_calls = [call for call in driver.calls if call.tx is not None]
    assert {call.tx for call in write_calls} == {1}
    assert len(driver.transactions) == 1
    (tx,) = driver.transactions
    assert (tx.kind, tx.committed, tx.timeout) == ("write", True, 7.5)
    assert {call.access_mode for call in write_calls} == {WRITE_ACCESS}
    assert {call.database for call in write_calls} == {"knowledge"}


async def test_failing_statement_rolls_back_and_raises_store_error() -> None:
    driver = FakeDriver().respond(SOURCE_MERGE, TransientError("lock timeout"))
    with pytest.raises(KnowledgeStoreError, match=r"operation failed \(TransientError"):
        await _upsert(driver, EMPLOYMENT)
    (tx,) = driver.transactions
    assert tx.rolled_back and not tx.committed


async def test_store_error_message_has_no_conversation_content() -> None:
    error = Neo4jError._hydrate_neo4j(
        code="Neo.ClientError.Schema.ConstraintValidationFailed",
        message="Node already exists with property name = 'Acme Inc'",
    )
    assert isinstance(error, ConstraintError)
    driver = FakeDriver().respond(CREATE_ENTITY, error)
    with pytest.raises(KnowledgeStoreError) as info:
        await _upsert(driver, EMPLOYMENT)
    assert "Acme" not in str(info.value)
    assert str(info.value) == (
        "knowledge store operation failed "
        "(ConstraintError, Neo.ClientError.Schema.ConstraintValidationFailed)"
    )


async def test_unexpected_error_is_wrapped() -> None:
    driver = FakeDriver().respond(RESOLVE, KeyError("Alice"))
    with pytest.raises(
        KnowledgeStoreError, match=r"^knowledge store operation failed \(KeyError\)$"
    ):
        await _upsert(driver, EMPLOYMENT)


# ---- AC13: unavailable --------------------------------------------------------------------


async def test_connect_failure_raises_unavailable_and_reconnects_next_call() -> None:
    driver = FakeDriver()
    connector = Connector(driver, failures=1)
    knowledge = fake_store(driver, connector)
    with pytest.raises(KnowledgeStoreError, match=r"^knowledge store unavailable \(OSError\)$"):
        await knowledge.upsert(EMPLOYMENT, SOURCE)
    await knowledge.upsert(EMPLOYMENT, SOURCE)
    assert connector.calls == 2


async def test_auth_error_raises_unavailable_without_credentials() -> None:
    driver = FakeDriver()
    connector = Connector(driver, failures=1, error=AuthError("bad credentials for writer"))
    with pytest.raises(KnowledgeStoreError) as info:
        await fake_store(driver, connector).vocabulary(10)
    assert str(info.value) == "knowledge store unavailable (AuthError)"
    assert "s3cret" not in str(info.value) and "writer" not in str(info.value)


@pytest.mark.parametrize(
    "error",
    [
        ServiceUnavailable("connection lost"),
        Neo4jError._hydrate_neo4j(code="Neo.ClientError.Database.DatabaseNotFound", message="x"),
        Neo4jError._hydrate_neo4j(
            code="Neo.TransientError.General.DatabaseUnavailable", message="x"
        ),
    ],
)
async def test_lost_connection_drops_driver_and_reconnects(error: Exception) -> None:
    driver = FakeDriver().respond(RESOLVE, error)
    connector = Connector(driver)
    knowledge = fake_store(driver, connector)
    with pytest.raises(KnowledgeStoreError, match=r"^knowledge store unavailable"):
        await knowledge.upsert(EMPLOYMENT, SOURCE)
    assert driver.closed
    driver.responses.clear()
    schema_runs = len(driver.queries("apoc.version"))
    await knowledge.upsert(EMPLOYMENT, SOURCE)
    assert connector.calls == 2
    assert len(driver.queries("apoc.version")) == schema_runs + 1


async def test_unavailable_during_apoc_check_is_reported_as_unavailable() -> None:
    driver = FakeDriver().respond(
        "apoc.version",
        Neo4jError._hydrate_neo4j(code="Neo.ClientError.Database.DatabaseNotFound", message="x"),
    )
    with pytest.raises(KnowledgeStoreError, match=r"^knowledge store unavailable"):
        await fake_store(driver).ensure_schema()


async def test_close_drops_driver() -> None:
    driver = FakeDriver()
    connector = Connector(driver)
    knowledge = fake_store(driver, connector)
    await knowledge.vocabulary(5)
    await knowledge.close()
    assert driver.closed
    await knowledge.vocabulary(5)
    assert connector.calls == 2


async def test_driver_close_error_does_not_mask_original_error() -> None:
    driver = FakeDriver().respond(RESOLVE, ServiceUnavailable("lost"))

    def broken_close() -> None:
        raise RuntimeError("already closed")

    driver.close = broken_close
    with pytest.raises(KnowledgeStoreError, match=r"unavailable \(ServiceUnavailable"):
        await _upsert(driver, EMPLOYMENT)


# ---- AC14: empty extraction -------------------------------------------------------------


async def test_empty_extraction_returns_zero_counts_without_connecting() -> None:
    driver = FakeDriver()
    connector = Connector(driver)
    result = await fake_store(driver, connector).upsert(Extraction(), SOURCE)
    assert result == UpsertResult()
    assert connector.calls == 0
    assert driver.calls == []


# ---- AC15: vocabulary -------------------------------------------------------------------


async def test_vocabulary_returns_active_entries_ordered_by_usage() -> None:
    driver = (
        FakeDriver()
        .respond(
            "MATCH (n:Class)",
            [
                {"name": "Person", "description": "A human.", "usage_count": 7},
                {"name": "Company", "description": "", "usage_count": 2},
            ],
        )
        .respond(
            "MATCH (n:RelationType)",
            [{"name": "WORKS_AT", "description": "Employed by.", "usage_count": 3}],
        )
    )
    classes, relation_types = await fake_store(driver).vocabulary(2)
    assert classes == [
        VocabularyEntry("Person", "A human.", 7),
        VocabularyEntry("Company", "", 2),
    ]
    assert relation_types == [VocabularyEntry("WORKS_AT", "Employed by.", 3)]
    for call in driver.calls:
        assert "WHERE n.status = 'active'" in call.query
        assert "ORDER BY usage_count DESC, name ASC" in call.query
        assert "LIMIT $limit" in call.query


async def test_vocabulary_passes_limit_and_uses_read_access() -> None:
    driver = FakeDriver()
    assert await fake_store(driver).vocabulary(3) == ([], [])
    assert [call.params for call in driver.calls] == [{"limit": 3}, {"limit": 3}]
    assert {call.access_mode for call in driver.calls} == {READ_ACCESS}
    assert {call.database for call in driver.calls} == {"knowledge"}
    (tx,) = driver.transactions
    assert (tx.kind, tx.timeout) == ("read", 7.5)
    assert not driver.queries("apoc.version")


async def test_vocabulary_null_values_become_defaults() -> None:
    driver = FakeDriver().respond(
        "MATCH (n:Class)", [{"name": "Person", "description": None, "usage_count": None}]
    )
    classes, _ = await fake_store(driver).vocabulary(1)
    assert classes == [VocabularyEntry("Person", "", 0)]


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
async def test_vocabulary_rejects_non_positive_limit(limit: Any) -> None:
    driver = FakeDriver()
    connector = Connector(driver)
    with pytest.raises(ValueError, match="limit"):
        await fake_store(driver, connector).vocabulary(limit)
    assert connector.calls == 0


async def test_vocabulary_unavailable_raises_store_error() -> None:
    driver = FakeDriver().respond("MATCH (n:Class)", ServiceUnavailable("down"))
    with pytest.raises(KnowledgeStoreError, match=r"^knowledge store unavailable"):
        await fake_store(driver).vocabulary(5)


# ---- clock --------------------------------------------------------------------------------


async def test_clock_is_read_once_per_upsert() -> None:
    driver = FakeDriver()
    knowledge = fake_store(driver)
    await knowledge.upsert(EMPLOYMENT, SOURCE)
    await knowledge.upsert(EMPLOYMENT, SOURCE)
    nows = [call.params["now"] for call in driver.queries(CLASSES)]
    assert nows == [T0, T0 + timedelta(minutes=1)]
    assert all(now.tzinfo is UTC for now in nows)


def test_default_clock_is_timezone_aware() -> None:
    assert store._utc_now().utcoffset() == timedelta(0)
    assert datetime.now(UTC) - store._utc_now() < timedelta(seconds=5)


def test_default_entity_ids_are_unique_hex() -> None:
    first, second = store._new_id(), store._new_id()
    assert first != second
    assert len(first) == 32 and int(first, 16) >= 0


async def test_entity_without_matchable_words_skips_fulltext_lookup() -> None:
    driver = FakeDriver()
    await _upsert(driver, Extraction(entities=(entity("c", "!!!", "!!!"),)))
    assert len(driver.queries(CREATE_ENTITY)) == 1
    assert driver.queries(FULLTEXT) == []


# ---- round-1 fixes: self-loops and reserved relation types -------------------------------


async def test_relation_between_refs_resolving_to_same_entity_is_skipped() -> None:
    driver = FakeDriver().respond(RESOLVE, [{"id": "X1", "name": "Acme", "norm_name": "acme"}])
    extraction = Extraction(
        entities=(entity("a", "Acme", "acme"), entity("b", "ACME", "acme")),
        relations=(relation("OWNS", subject="a", obj="b"),),
    )
    result = await _upsert(driver, extraction)
    assert driver.queries(MERGE_RELATION) == []
    assert driver.queries(RELATION_TYPES) == []
    assert (result.relations_created, result.relations_skipped) == (0, 1)


async def test_ref_level_self_loop_is_skipped() -> None:
    driver = FakeDriver()
    extraction = Extraction(entities=(ACME,), relations=(relation("OWNS", subject="c", obj="c"),))
    result = await _upsert(driver, extraction)
    assert driver.queries(MERGE_RELATION) == []
    assert result.relations_skipped == 1


async def test_self_subclass_pair_is_skipped() -> None:
    driver = FakeDriver()
    extraction = Extraction(
        subclasses=(ExtractedSubclass("Laptop", "Laptop"), ExtractedSubclass("Laptop", "Product"))
    )
    await _upsert(driver, extraction)
    assert [call.params for call in driver.queries(SUBCLASS_REVERSE)] == [
        {"sub": "Laptop", "super": "Product"}
    ]
    assert [call.params for call in driver.queries(SUBCLASS_MERGE)] == [
        {"sub": "Laptop", "super": "Product"}
    ]


async def test_only_self_subclass_pair_writes_no_class() -> None:
    driver = FakeDriver()
    await _upsert(driver, Extraction(subclasses=(ExtractedSubclass("Laptop", "Laptop"),)))
    assert driver.queries(CLASSES) == []
    assert driver.queries(SUBCLASS_MERGE) == []


@pytest.mark.parametrize("reserved", sorted(store.RESERVED_RELATION_TYPES))
async def test_meta_model_relation_types_are_skipped(reserved: str) -> None:
    driver = FakeDriver()
    extraction = Extraction(
        entities=(ALICE, ACME), relations=(relation(reserved), relation("FOUNDED"))
    )
    result = await _upsert(driver, extraction)
    assert result.relations_skipped == 1
    assert [call.params["type"] for call in driver.queries(MERGE_RELATION)] == ["FOUNDED"]
    (types,) = driver.queries(RELATION_TYPES)
    assert [item["name"] for item in types.params["items"]] == ["FOUNDED"]


def test_reserved_relation_types_cover_the_meta_model_links() -> None:
    assert {
        "INSTANCE_OF",
        "SUBCLASS_OF",
        "MENTIONS",
        "POSSIBLY_SAME_AS",
        "MERGED_INTO",
    } == store.RESERVED_RELATION_TYPES
