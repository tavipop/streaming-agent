"""Fakes for the knowledge read tools: an ontology-aware FakeGraph (no network, no real driver)."""

import itertools
from typing import Any

from graph_fakes import Connector, FakeGraph
from streaming_agent.integrations.graph import GraphSettings
from streaming_agent.knowledge.reader import KnowledgeReader, new_reader, ontology_statements

KNOWLEDGE_SETTINGS = GraphSettings(
    uri="bolt://graph:7687",
    username="neo4j",
    password="s3cret",
    database="knowledge",
    timeout_s=7.5,
    max_rows=2,
)

# Rows as the fixed ontology statements return them (already filtered, ordered and capped).
ONTOLOGY: dict[str, list[dict[str, Any]]] = {
    "classes": [
        {
            "name": "Person",
            "description": "A human being",
            "usage_count": 7,
            "superclasses": ["Agent"],
        },
        {"name": "Agent", "description": "", "usage_count": 3, "superclasses": []},
    ],
    "relation_types": [
        {
            "name": "WORKS_FOR",
            "description": "Employment",
            "domain": ["Person"],
            "range": ["Organisation"],
            "usage_count": 5,
        }
    ],
    "property_keys": [{"name": "birth_year", "usage_count": 2}],
}


class OntologyGraph(FakeGraph):
    """Answers each fixed ontology statement with its rows; any other query gets `rows`."""

    def __init__(
        self,
        ontology: dict[str, list[dict[str, Any]]] | None = None,
        rows: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        super().__init__(rows=rows, error=error)
        self.ontology = ontology if ontology is not None else ONTOLOGY
        self.params: list[dict[str, Any] | None] = []

    def query(
        self,
        query: str,
        params: dict[str, Any] | None = None,
        session_params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        self.params.append(params)
        rows = super().query(query, params, session_params)
        for key, (statement, _) in ontology_statements(1).items():
            if query == statement.strip():
                return self.ontology.get(key, [])
        return rows


def fake_reader(
    backend: FakeGraph,
    connector: Connector | None = None,
    vocab_size: int = 3,
    settings: GraphSettings = KNOWLEDGE_SETTINGS,
) -> KnowledgeReader:
    """Reader whose clock advances 0.25 s per reading, so every call takes 250 ms."""
    ticks = itertools.count(start=1.0, step=0.25)
    return new_reader(
        settings,
        vocab_size,
        connect=connector or Connector(backend),
        clock=lambda: next(ticks),
    )
