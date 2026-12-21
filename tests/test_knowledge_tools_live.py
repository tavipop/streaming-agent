"""Knowledge read tools against the real API, with a fake knowledge backend. Run with:
uv run pytest -m live

Needs ANTHROPIC_API_KEY only: both Neo4j clients are replaced by in-process fakes (the in-process
MCP tool handlers run in this test process), so no database is contacted.
"""

import os
from dataclasses import replace

import pytest

from graph_fakes import FakeGraph, fake_client
from reader_fakes import OntologyGraph, fake_reader
from streaming_agent import AgentConfig, StreamingAgent
from streaming_agent.events import AgentEvent, TextDelta, ToolCallFinished, TurnFinished
from streaming_agent.integrations import graph
from streaming_agent.integrations.graph import GraphClient, GraphSettings
from streaming_agent.knowledge import reader
from streaming_agent.knowledge.reader import KnowledgeReader

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set"),
]

SCHEMA_TOOL = "mcp__agent_tools__knowledge_schema"
QUERY_TOOL = "mcp__agent_tools__knowledge_query"
ONTOLOGY = {
    "classes": [
        {"name": "Person", "description": "A human being", "usage_count": 4, "superclasses": []},
        {"name": "Organisation", "description": "A company", "usage_count": 2, "superclasses": []},
    ],
    "relation_types": [
        {
            "name": "WORKS_FOR",
            "description": "Person is employed by organisation",
            "domain": ["Person"],
            "range": ["Organisation"],
            "usage_count": 3,
        }
    ],
    "property_keys": [],
}
FACT = {
    "person": "Ana Pop",
    "employer": "Zanthor Robotics",
    "asserted_by": ["user"],
    "confidence": 0.95,
}


@pytest.fixture
def fake_backends(monkeypatch: pytest.MonkeyPatch) -> OntologyGraph:
    backend = OntologyGraph(ontology=ONTOLOGY, rows=[FACT])

    def knowledge(settings: GraphSettings, vocab_size: int) -> KnowledgeReader:
        return fake_reader(backend, vocab_size=vocab_size)

    def retail(settings: GraphSettings) -> GraphClient:
        return fake_client(FakeGraph())

    monkeypatch.setattr(reader, "shared_reader", knowledge)
    monkeypatch.setattr(graph, "shared_client", retail)
    return backend


async def test_agent_reads_the_schema_before_querying_a_remembered_fact(
    fake_backends: OntologyGraph,
) -> None:
    config = replace(
        AgentConfig.from_env(), neo4j_uri="bolt://fake:7687", knowledge_tools_enabled=True
    )
    async with StreamingAgent(config) as agent:
        events: list[AgentEvent] = [
            e async for e in agent.send("From what you remember, where does Ana Pop work?")
        ]

    calls = [e.name for e in events if isinstance(e, ToolCallFinished)]
    assert SCHEMA_TOOL in calls and QUERY_TOOL in calls, calls
    assert calls.index(SCHEMA_TOOL) < calls.index(QUERY_TOOL)
    final = events[-1]
    assert isinstance(final, TurnFinished) and not final.is_error
    answer = final.result or "".join(e.text for e in events if isinstance(e, TextDelta))
    assert "zanthor" in answer.lower()
