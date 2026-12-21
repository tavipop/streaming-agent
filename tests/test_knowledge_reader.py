"""Offline tests for the knowledge read side (knowledge/reader.py) with fake backends."""

import json
from typing import Any

import pytest
from neo4j import READ_ACCESS
from neo4j.exceptions import AuthError, CypherSyntaxError, Neo4jError, ServiceUnavailable

from graph_fakes import SETTINGS, Connector
from reader_fakes import KNOWLEDGE_SETTINGS, OntologyGraph, fake_reader
from streaming_agent.config import AgentConfig
from streaming_agent.integrations import graph
from streaming_agent.knowledge import reader


def _db_not_found() -> Neo4jError:
    return Neo4jError._hydrate_neo4j(
        code="Neo.ClientError.Database.DatabaseNotFound", message="Database does not exist"
    )


# ---- AC4: knowledge_schema -----------------------------------------------------------


async def test_schema_returns_classes_with_superclasses() -> None:
    result = await fake_reader(OntologyGraph()).schema()
    assert result["classes"] == [
        {
            "name": "Person",
            "description": "A human being",
            "usage_count": 7,
            "superclasses": ["Agent"],
        },
        {"name": "Agent", "description": "", "usage_count": 3, "superclasses": []},
    ]


async def test_schema_returns_relation_types_with_domain_and_range() -> None:
    result = await fake_reader(OntologyGraph()).schema()
    assert result["relation_types"] == [
        {
            "name": "WORKS_FOR",
            "description": "Employment",
            "domain": ["Person"],
            "range": ["Organisation"],
            "usage_count": 5,
        }
    ]


async def test_schema_returns_property_key_names_meta_model_and_duration() -> None:
    result = await fake_reader(OntologyGraph()).schema()
    assert result["property_keys"] == ["birth_year"]
    assert result["meta_model"] == reader.META_MODEL
    assert result["duration_ms"] == 250.0
    assert list(result) == [
        "classes",
        "relation_types",
        "property_keys",
        "meta_model",
        "duration_ms",
    ]


async def test_schema_of_empty_ontology_has_empty_lists() -> None:
    result = await fake_reader(OntologyGraph(ontology={})).schema()
    assert (result["classes"], result["relation_types"], result["property_keys"]) == ([], [], [])
    assert result["meta_model"] == reader.META_MODEL


async def test_schema_passes_vocab_size_as_limit_parameter() -> None:
    backend = OntologyGraph()
    await fake_reader(backend, vocab_size=4).schema()
    assert backend.params == [{"limit": 4}] * 3


async def test_schema_runs_three_fixed_statements_in_read_sessions() -> None:
    backend = OntologyGraph()
    await fake_reader(backend).schema()
    assert [statement for statement, _ in backend.calls] == [
        statement.strip() for statement, _ in reader.ontology_statements(1).values()
    ]
    assert {str(session) for _, session in backend.calls} == {
        str({"default_access_mode": READ_ACCESS})
    }


@pytest.mark.parametrize("key", ["classes", "relation_types", "property_keys"])
def test_ontology_statements_return_only_active_entries_most_used_first(key: str) -> None:
    statement, params = reader.ontology_statements(9)[key]
    assert "status = 'active'" in statement
    assert "usage_count DESC" in statement
    assert "LIMIT $limit" in statement
    assert params == {"limit": 9}


def test_class_statement_keeps_only_active_superclasses() -> None:
    statement, _ = reader.ontology_statements(1)["classes"]
    assert "(c)-[:SUBCLASS_OF]->(s:Class) WHERE s.status = 'active'" in statement


@pytest.mark.parametrize("key", ["classes", "relation_types", "property_keys"])
def test_ontology_statements_pass_the_read_only_guard(key: str) -> None:
    statement, _ = reader.ontology_statements(1)[key]
    assert graph.validate_read_only(statement) == statement.strip()


def test_shape_ontology_skips_nameless_rows_and_coerces_values() -> None:
    shaped = reader.shape_ontology(
        [{"name": None}, {"name": "Person", "usage_count": True, "superclasses": "Agent"}],
        [{"name": "KNOWS", "domain": None, "range": ["Person", None]}],
        [{"name": ""}, {"name": "age"}],
    )
    assert shaped["classes"] == [
        {"name": "Person", "description": "", "usage_count": 0, "superclasses": []}
    ]
    assert shaped["relation_types"] == [
        {"name": "KNOWS", "description": "", "domain": [], "range": ["Person"], "usage_count": 0}
    ]
    assert shaped["property_keys"] == ["age"]


@pytest.mark.parametrize(
    "fragment", ["prop_<key>", "INSTANCE_OF", "asserted_by", "confidence", "count", "sources"]
)
def test_meta_model_describes_entities_and_fact_provenance(fragment: str) -> None:
    assert fragment in reader.META_MODEL


@pytest.mark.parametrize("fragment", ["Source", "MENTIONS", "POSSIBLY_SAME_AS", "SUBCLASS_OF"])
def test_meta_model_describes_sources_and_possible_duplicates(fragment: str) -> None:
    assert fragment in reader.META_MODEL


async def test_schema_reports_unavailable_without_credentials() -> None:
    backend = OntologyGraph()
    result = await fake_reader(backend, Connector(backend, failures=1)).schema()
    assert result == {
        "error": "knowledge database unavailable",
        "error_class": "ValueError",
        "duration_ms": 250.0,
    }
    assert "s3cret" not in json.dumps(result)


async def test_schema_reports_missing_database_as_unavailable() -> None:
    result = await fake_reader(OntologyGraph(error=_db_not_found())).schema()
    assert (result["error"], result["error_class"]) == (
        "knowledge database unavailable",
        "ClientError",
    )


# ---- AC5 / AC6 / AC7: knowledge_query ------------------------------------------------


async def test_query_runs_in_read_session_and_caps_rows() -> None:
    backend = OntologyGraph(rows=[{"n": i} for i in range(3)])
    result = await fake_reader(backend).run("MATCH (e:Entity) RETURN e.name AS n LIMIT 3")
    assert result == {
        "row_count": 3,
        "returned": 2,
        "truncated": True,
        "duration_ms": 250.0,
        "rows": [{"n": 0}, {"n": 1}],
    }
    assert backend.calls == [
        ("MATCH (e:Entity) RETURN e.name AS n LIMIT 3", {"default_access_mode": READ_ACCESS})
    ]


@pytest.mark.parametrize(
    "cypher",
    [
        "CREATE (e:Entity {name: 'x'})",
        "MERGE (e:Entity {name: 'x'}) RETURN e",
        "MATCH (e:Entity) DELETE e",
        "MATCH (e:Entity) SET e.name = 'x'",
        "MATCH (a:Entity), (b:Entity) CALL apoc.merge.relationship(a, 'X', {}, {}, b, {}) "
        "YIELD rel RETURN rel",
        "CALL dbms.components() YIELD name RETURN name",
        "MATCH (n) RETURN n; MATCH (m) DETACH DELETE m",
        42,
    ],
)
async def test_write_queries_are_rejected_before_reaching_the_database(cypher: object) -> None:
    backend = OntologyGraph()
    connector = Connector(backend)
    result = await fake_reader(backend, connector).run(cypher)
    assert result["error_class"] == "GraphQueryRejected"
    assert backend.calls == []
    assert connector.calls == 0


@pytest.mark.parametrize(
    "error", [ServiceUnavailable("down"), AuthError("bad credentials"), _db_not_found()]
)
async def test_query_reports_unavailable_database(error: Exception) -> None:
    result = await fake_reader(OntologyGraph(error=error)).run("MATCH (e) RETURN e LIMIT 1")
    assert result == {
        "error": "knowledge database unavailable",
        "error_class": type(error).__name__,
        "duration_ms": 250.0,
    }


async def test_connect_failure_reports_unavailable_and_retries() -> None:
    backend = OntologyGraph(rows=[{"n": 1}])
    connector = Connector(backend, failures=1)
    knowledge = fake_reader(backend, connector)
    failed = await knowledge.run("MATCH (e) RETURN e LIMIT 1")
    assert failed["error"] == "knowledge database unavailable"
    assert "s3cret" not in json.dumps(failed)
    assert (await knowledge.run("MATCH (e) RETURN e LIMIT 1"))["rows"] == [{"n": 1}]
    assert connector.calls == 2


async def test_cypher_error_is_returned_for_correction() -> None:
    backend = OntologyGraph(error=CypherSyntaxError("Invalid input 'RETRN'"))
    result = await fake_reader(backend).run("MATCH (e) RETRN e")
    assert (result["error"], result["error_class"]) == (
        "Invalid input 'RETRN'",
        "CypherSyntaxError",
    )


async def test_connects_lazily_and_only_once() -> None:
    backend = OntologyGraph()
    connector = Connector(backend)
    knowledge = fake_reader(backend, connector)
    assert connector.calls == 0
    await knowledge.schema()
    await knowledge.run("MATCH (e) RETURN e LIMIT 1")
    assert connector.calls == 1


async def test_default_connect_skips_the_apoc_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeNeo4jGraph:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def query(
            self,
            query: str,
            params: dict[str, Any] | None = None,
            session_params: dict[str, Any] | None = None,
        ) -> list[dict[str, Any]]:
            return []

    monkeypatch.setattr("langchain_neo4j.Neo4jGraph", FakeNeo4jGraph)
    await reader.new_reader(KNOWLEDGE_SETTINGS, 3).run("MATCH (e) RETURN e LIMIT 1")
    assert captured["refresh_schema"] is False
    assert captured["database"] == "knowledge"


# ---- settings, sharing, guidance -----------------------------------------------------


def test_reader_settings_use_knowledge_database_and_graph_limits() -> None:
    config = AgentConfig(
        neo4j_uri="bolt://graph:7687",
        neo4j_username="reader",
        neo4j_password="s3cret",
        neo4j_database="retail",
        knowledge_database="kb",
        graph_query_timeout_s=3.0,
        graph_max_rows=7,
        knowledge_tools_enabled=True,
    )
    assert reader.reader_settings(config) == graph.GraphSettings(
        uri="bolt://graph:7687",
        username="reader",
        password="s3cret",
        database="kb",
        timeout_s=3.0,
        max_rows=7,
    )


@pytest.mark.parametrize(
    "config",
    [
        AgentConfig(),
        AgentConfig(neo4j_uri="bolt://graph:7687"),
        AgentConfig(knowledge_tools_enabled=True),
    ],
)
def test_reader_settings_are_none_unless_tools_active(config: AgentConfig) -> None:
    assert reader.reader_settings(config) is None


def test_shared_reader_is_reused_per_settings() -> None:
    assert reader.shared_reader(KNOWLEDGE_SETTINGS, 3) is reader.shared_reader(
        KNOWLEDGE_SETTINGS, 3
    )


def test_shared_reader_never_shares_the_retail_client() -> None:
    knowledge = reader.shared_reader(SETTINGS, 3)
    assert knowledge.client is not graph.shared_client(SETTINGS)


@pytest.mark.parametrize(
    "fragment",
    [
        "Always call knowledge_schema first",
        "use only the classes, relation types and property keys it returns",
        "norm_name or norm_aliases (lowercase) or by name",
        "INSTANCE_OF",
        "Always add a LIMIT (at most 30)",
        "never invent facts",
        "asserted_by contains 'user'",
        "higher confidence",
        "asserted only by the assistant or has low confidence",
        "not in the knowledge base",
        "retry at most 2 times",
        "If the knowledge database is unavailable, say so",
        "keep using the graph_* tools",
        "earlier conversations",
    ],
)
def test_prompt_guidance_has_every_instruction(fragment: str) -> None:
    assert fragment in reader.prompt_guidance(30)
