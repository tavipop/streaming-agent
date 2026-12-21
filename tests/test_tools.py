import json
from dataclasses import replace
from typing import Any

import pytest

from graph_fakes import SCHEMA, Connector, FakeGraph, fake_client
from reader_fakes import OntologyGraph, fake_reader
from streaming_agent.config import AgentConfig
from streaming_agent.integrations import news
from streaming_agent.integrations.graph import GraphSettings
from streaming_agent.knowledge import reader as knowledge_reader
from streaming_agent.knowledge.reader import KnowledgeReader
from streaming_agent.tools import registry as tools


async def test_add() -> None:
    result = await tools.add.handler({"a": 2, "b": 3.5})
    assert result["content"][0]["text"] == "5.5"


async def test_current_time_is_iso() -> None:
    result = await tools.current_time.handler({})
    assert "T" in result["content"][0]["text"]


def test_allowed_tool_names_are_namespaced() -> None:
    names = tools.allowed_tool_names(tools.TOOLS)
    assert f"mcp__{tools.SERVER_NAME}__add" in names
    assert len(names) == len(tools.TOOLS)


async def test_search_geopolitical_news_returns_json(monkeypatch: pytest.MonkeyPatch) -> None:
    article = {
        "title": "t",
        "url": "https://example.com",
        "domain": "example.com",
        "source_country": "",
        "published": "2026-10-20T00:00:00Z",
    }

    async def fake_fetch(query: str, timespan: str, max_results: int) -> list[dict[str, str]]:
        assert (query, timespan, max_results) == ("sanctions", "7d", 20)
        return [article]

    monkeypatch.setattr(news, "fetch_articles", fake_fetch)
    result = await tools.search_geopolitical_news.handler({"query": "sanctions"})
    assert "is_error" not in result
    assert json.loads(result["content"][0]["text"]) == [article]


async def test_search_geopolitical_news_reports_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    async def failing_fetch(*args: object, **kwargs: object) -> None:
        raise news.NewsSearchError("rate limited")

    monkeypatch.setattr(news, "fetch_articles", failing_fetch)
    result = await tools.search_geopolitical_news.handler({"query": "sanctions"})
    assert result["is_error"] is True
    assert "rate limited" in result["content"][0]["text"]


async def test_validate_news_events_ok_and_error() -> None:
    event = {
        "event_date": "2026-10-20",
        "event_summary": "s",
        "details": "d",
        "references": ["https://example.com"],
    }
    ok = await tools.validate_news_events.handler({"events": [event]})
    assert json.loads(ok["content"][0]["text"]) == [event]

    bad = await tools.validate_news_events.handler({"events": [{**event, "references": []}]})
    assert bad["is_error"] is True


def _graph_tools(backend: FakeGraph) -> dict[str, Any]:
    return {t.name: t for t in tools.graph_tools(fake_client(backend))}


def test_graph_tools_disabled_without_neo4j_uri() -> None:
    assert tools.enabled_tools(AgentConfig()) == tools.TOOLS


def test_graph_tools_enabled_with_neo4j_uri() -> None:
    enabled = tools.enabled_tools(AgentConfig(neo4j_uri="bolt://graph:7687"))
    names = tools.allowed_tool_names(enabled)
    assert names[: len(tools.TOOLS)] == tools.allowed_tool_names(tools.TOOLS)
    assert names[len(tools.TOOLS) :] == [
        "mcp__agent_tools__graph_schema",
        "mcp__agent_tools__graph_query",
    ]


async def test_graph_schema_tool_returns_schema() -> None:
    result = await _graph_tools(FakeGraph())["graph_schema"].handler({})
    assert "is_error" not in result
    assert json.loads(result["content"][0]["text"])["schema"] == SCHEMA


async def test_graph_query_tool_returns_rows_as_json() -> None:
    backend = FakeGraph(rows=[{"email": "ana@example.com"}])
    result = await _graph_tools(backend)["graph_query"].handler(
        {"cypher": "MATCH (c:Customer) RETURN c.email AS email LIMIT 1"}
    )
    assert "is_error" not in result
    assert json.loads(result["content"][0]["text"])["rows"] == [{"email": "ana@example.com"}]


async def test_graph_query_tool_flags_rejected_query_as_error() -> None:
    result = await _graph_tools(FakeGraph())["graph_query"].handler(
        {"cypher": "CREATE (c:Customer)"}
    )
    assert result["is_error"] is True
    assert "read-only" in json.loads(result["content"][0]["text"])["error"]


async def test_graph_query_tool_requires_string_cypher() -> None:
    result = await _graph_tools(FakeGraph())["graph_query"].handler({"cypher": 42})
    assert result["is_error"] is True
    assert json.loads(result["content"][0]["text"])["error"] == "cypher must be a string"


async def test_graph_query_tool_turns_unexpected_errors_into_results() -> None:
    backend = FakeGraph(error=RuntimeError("Cannot perform operations - connection closed"))
    result = await _graph_tools(backend)["graph_query"].handler(
        {"cypher": "MATCH (c:Customer) RETURN c LIMIT 1"}
    )
    assert result["is_error"] is True
    assert json.loads(result["content"][0]["text"])["error_class"] == "RuntimeError"


# ---- knowledge read tools (ITEM-8) -----------------------------------------------------

KNOWLEDGE_ON = AgentConfig(neo4j_uri="bolt://graph:7687", knowledge_tools_enabled=True)


def _knowledge_tools(backend: OntologyGraph) -> dict[str, Any]:
    return {t.name: t for t in tools.knowledge_tools(fake_reader(backend))}


def _no_reader(*args: object) -> None:
    raise AssertionError("no knowledge reader may be created")


@pytest.mark.parametrize(
    "config",
    [
        AgentConfig(),
        AgentConfig(neo4j_uri="bolt://graph:7687"),
        AgentConfig(knowledge_tools_enabled=True),
    ],
)
def test_knowledge_tools_off_unless_enabled_with_neo4j_uri(
    monkeypatch: pytest.MonkeyPatch, config: AgentConfig
) -> None:
    monkeypatch.setattr(knowledge_reader, "shared_reader", _no_reader)
    names = tools.allowed_tool_names(tools.enabled_tools(config))
    assert not [name for name in names if "knowledge" in name]


def test_knowledge_tools_follow_base_and_graph_tools() -> None:
    names = tools.allowed_tool_names(tools.enabled_tools(KNOWLEDGE_ON))
    assert names == [
        *tools.allowed_tool_names(tools.TOOLS),
        "mcp__agent_tools__graph_schema",
        "mcp__agent_tools__graph_query",
        "mcp__agent_tools__knowledge_schema",
        "mcp__agent_tools__knowledge_query",
    ]


def test_knowledge_tools_use_the_shared_reader_with_vocab_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[GraphSettings, int]] = []

    def recording(settings: GraphSettings, vocab_size: int) -> KnowledgeReader:
        seen.append((settings, vocab_size))
        return fake_reader(OntologyGraph())

    monkeypatch.setattr(knowledge_reader, "shared_reader", recording)
    tools.enabled_tools(replace(KNOWLEDGE_ON, knowledge_vocab_size=12, knowledge_database="kb"))
    ((settings, vocab_size),) = seen
    assert (settings.database, vocab_size) == ("kb", 12)


async def test_knowledge_schema_tool_returns_ontology_json() -> None:
    result = await _knowledge_tools(OntologyGraph())["knowledge_schema"].handler({})
    assert "is_error" not in result
    payload = json.loads(result["content"][0]["text"])
    assert [c["name"] for c in payload["classes"]] == ["Person", "Agent"]
    assert payload["property_keys"] == ["birth_year"]


async def test_knowledge_query_tool_returns_rows_as_json() -> None:
    backend = OntologyGraph(rows=[{"employer": "Acme"}])
    result = await _knowledge_tools(backend)["knowledge_query"].handler(
        {"cypher": "MATCH (e:Entity)-[:WORKS_FOR]->(o) RETURN o.name AS employer LIMIT 1"}
    )
    assert "is_error" not in result
    assert json.loads(result["content"][0]["text"])["rows"] == [{"employer": "Acme"}]


async def test_knowledge_query_tool_flags_rejected_query_as_error() -> None:
    backend = OntologyGraph()
    result = await _knowledge_tools(backend)["knowledge_query"].handler(
        {"cypher": "MERGE (e:Entity {name: 'x'})"}
    )
    assert result["is_error"] is True
    assert json.loads(result["content"][0]["text"])["error_class"] == "GraphQueryRejected"
    assert backend.calls == []


@pytest.mark.parametrize("name", ["knowledge_schema", "knowledge_query"])
async def test_knowledge_tools_report_unavailable_database_as_error(name: str) -> None:
    backend = OntologyGraph()
    tool = {t.name: t for t in tools.knowledge_tools(fake_reader(backend, Connector(backend, 1)))}
    result = await tool[name].handler({"cypher": "MATCH (e) RETURN e LIMIT 1"})
    assert result["is_error"] is True
    text = result["content"][0]["text"]
    assert json.loads(text)["error"] == "knowledge database unavailable"
    assert "s3cret" not in text


def test_tool_databases_map_enabled_database_tools_to_their_database() -> None:
    config = replace(KNOWLEDGE_ON, neo4j_database="retail", knowledge_database="kb")
    assert tools.tool_databases(config) == {
        "graph_query": "retail",
        "graph_schema": "retail",
        "knowledge_query": "kb",
        "knowledge_schema": "kb",
    }


def test_tool_databases_only_graph_without_knowledge_tools() -> None:
    config = AgentConfig(neo4j_uri="bolt://graph:7687", neo4j_database="retail")
    assert tools.tool_databases(config) == {"graph_query": "retail", "graph_schema": "retail"}


def test_tool_databases_empty_without_neo4j_uri() -> None:
    assert tools.tool_databases(AgentConfig(knowledge_tools_enabled=True)) == {}
