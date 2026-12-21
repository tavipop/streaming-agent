"""Knowledge read side: the ontology and read-only Cypher over the knowledge database. No SDK types.

tools/registry.py wraps `KnowledgeReader` as the `knowledge_schema` / `knowledge_query` agent
tools. Reads go through a read-only `GraphClient` (integrations/graph.py): READ sessions, the
`validate_read_only()` guard, row capping and the same error shaping as the retail graph tools.
The client has its own driver, separate from the retail graph client and from the
`KnowledgeStore` writer (knowledge/store.py), so it is never used to write.

`knowledge_schema` reads the ontology nodes written by the store (not APOC's structural schema):
active `Class`, `RelationType` and `PropertyKey` nodes, most used first, capped per list.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from typing import Any

from streaming_agent.config import AgentConfig
from streaming_agent.integrations.graph import (
    GraphBackend,
    GraphClient,
    GraphSettings,
    connect_neo4j,
)

TOOL_NAMES = frozenset({"knowledge_schema", "knowledge_query"})
UNAVAILABLE_MESSAGE = "knowledge database unavailable"

META_MODEL = (
    "Facts are (:Entity) nodes with name, norm_name (lowercase, no punctuation or leading "
    "article), aliases, norm_aliases and their properties stored as prop_<key> (keys from "
    "property_keys). Each entity has [:INSTANCE_OF] to its (:Class {name}); classes link to "
    "superclasses with [:SUBCLASS_OF]. Facts between entities are relationships whose type is a "
    "relation_types name, e.g. (a:Entity)-[r:WORKS_FOR]->(b:Entity), with provenance properties "
    "asserted_by (list of 'user' / 'assistant'), confidence (0-1), count, sources (list of "
    "'<session>:<turn>'), first_seen and last_seen. (:Source {session_id, turn, ts}) nodes have "
    "[:MENTIONS] to the entities a conversation turn mentioned. [:POSSIBLY_SAME_AS {score}] links "
    "entities that may be duplicates. Only entries with status 'active' are current."
)

_CLASSES = """
MATCH (c:Class) WHERE c.status = 'active'
WITH c, coalesce(c.usage_count, 0) AS usage_count
ORDER BY usage_count DESC, c.name ASC
LIMIT $limit
OPTIONAL MATCH (c)-[:SUBCLASS_OF]->(s:Class) WHERE s.status = 'active'
WITH c, usage_count, s
ORDER BY s.name ASC
RETURN c.name AS name, coalesce(c.description, '') AS description, usage_count,
       collect(s.name) AS superclasses
ORDER BY usage_count DESC, name ASC
"""

_RELATION_TYPES = """
MATCH (t:RelationType) WHERE t.status = 'active'
RETURN t.name AS name, coalesce(t.description, '') AS description,
       coalesce(t.domain, []) AS domain, coalesce(t.range, []) AS range,
       coalesce(t.usage_count, 0) AS usage_count
ORDER BY usage_count DESC, name ASC
LIMIT $limit
"""

_PROPERTY_KEYS = """
MATCH (p:PropertyKey) WHERE p.status = 'active'
RETURN p.name AS name, coalesce(p.usage_count, 0) AS usage_count
ORDER BY usage_count DESC, name ASC
LIMIT $limit
"""


def ontology_statements(limit: int) -> dict[str, tuple[str, dict[str, Any]]]:
    """The fixed ontology reads, each capped at `limit` rows."""
    params = {"limit": limit}
    return {
        "classes": (_CLASSES, params),
        "relation_types": (_RELATION_TYPES, params),
        "property_keys": (_PROPERTY_KEYS, params),
    }


def shape_ontology(
    classes: list[dict[str, Any]],
    relation_types: list[dict[str, Any]],
    property_keys: list[dict[str, Any]],
) -> dict[str, Any]:
    """Tool payload from the ontology rows (rows without a name are skipped)."""
    return {
        "classes": [
            {
                "name": str(row["name"]),
                "description": str(row.get("description") or ""),
                "usage_count": _count(row),
                "superclasses": _names(row.get("superclasses")),
            }
            for row in classes
            if row.get("name")
        ],
        "relation_types": [
            {
                "name": str(row["name"]),
                "description": str(row.get("description") or ""),
                "domain": _names(row.get("domain")),
                "range": _names(row.get("range")),
                "usage_count": _count(row),
            }
            for row in relation_types
            if row.get("name")
        ],
        "property_keys": [str(row["name"]) for row in property_keys if row.get("name")],
        "meta_model": META_MODEL,
    }


def _count(row: dict[str, Any]) -> int:
    value = row.get("usage_count")
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _names(value: object) -> list[str]:
    return [str(item) for item in value if item] if isinstance(value, list) else []


def prompt_guidance(max_rows: int) -> str:
    """System-prompt section added when the knowledge read tools are enabled."""
    return (
        "Knowledge graph (Neo4j, shared across conversations): facts learned in earlier "
        "conversations about people, organisations, concepts and their relations are stored "
        "as a formal ontology. Use knowledge_schema and knowledge_query for those questions. "
        "Retail data is not in the knowledge graph: keep using the graph_* tools (graph_schema, "
        "graph_query) for it. Always call knowledge_schema first, because the ontology "
        "evolves, and use only the classes, relation types and property keys it returns "
        "(entity properties are stored as prop_<key>). Then write ONE read-only Cypher query "
        "and run it with knowledge_query. Match entities by norm_name or norm_aliases "
        "(lowercase) or by name, and classes through (e:Entity)-[:INSTANCE_OF]->(:Class "
        f"{{name: ...}}). Always add a LIMIT (at most {max_rows}). Never try to modify data.\n"
        "Answer only from rows returned by knowledge_query and never invent facts. Prefer "
        "facts whose asserted_by contains 'user' and with a higher confidence, and say when a "
        "fact was asserted only by the assistant or has low confidence. If nothing matches, "
        "say that it is not in the knowledge base. If knowledge_query returns an error, fix the "
        "query and retry at most 2 times, then explain in plain language that the question "
        "could not be answered. If the knowledge database is unavailable, say so."
    )


class KnowledgeReader:
    """Read-only access to the knowledge database through one GraphClient."""

    def __init__(self, client: GraphClient, vocab_size: int) -> None:
        self.client = client
        self.vocab_size = vocab_size

    async def schema(self) -> dict[str, Any]:
        """The current ontology as {classes, relation_types, property_keys, meta_model,
        duration_ms}, or {error, error_class, duration_ms}."""
        result = await self.client.fetch(ontology_statements(self.vocab_size))
        if "error" in result:
            return result
        payload = shape_ontology(
            result["classes"], result["relation_types"], result["property_keys"]
        )
        payload["duration_ms"] = result["duration_ms"]
        return payload

    async def run(self, cypher: object) -> dict[str, Any]:
        """Run ONE read-only Cypher query; same result shape as graph_query."""
        return await self.client.run(cypher)


def reader_settings(config: AgentConfig) -> GraphSettings | None:
    """Read settings for the knowledge database; None unless the read tools are active."""
    if not config.knowledge_tools_active or config.neo4j_uri is None:
        return None
    return GraphSettings(
        uri=config.neo4j_uri,
        username=config.neo4j_username,
        password=config.neo4j_password,
        database=config.knowledge_database,
        timeout_s=config.graph_query_timeout_s,
        max_rows=config.graph_max_rows,
    )


def _connect(settings: GraphSettings) -> GraphBackend:
    return connect_neo4j(settings, refresh_schema=False)  # ontology nodes, not APOC's schema


def new_reader(
    settings: GraphSettings,
    vocab_size: int,
    *,
    connect: Callable[[GraphSettings], GraphBackend] = _connect,
    clock: Callable[[], float] = time.perf_counter,
) -> KnowledgeReader:
    """A reader on its own GraphClient; a missing database is reported as unavailable."""
    client = GraphClient(
        settings,
        connect=connect,
        clock=clock,
        unavailable_message=UNAVAILABLE_MESSAGE,
        database_not_found_unavailable=True,
    )
    return KnowledgeReader(client, vocab_size)


@functools.cache
def shared_reader(settings: GraphSettings, vocab_size: int) -> KnowledgeReader:
    """One reader (one driver pool) per process and settings, shared by all sessions."""
    return new_reader(settings, vocab_size)
