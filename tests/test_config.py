import logging

import pytest

from streaming_agent.config import AgentConfig
from streaming_agent.core.agent import build_options
from streaming_agent.knowledge import reader as knowledge_reader
from streaming_agent.tools import registry as tools


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("AGENT_MAX_TURNS", "3")
    cfg = AgentConfig.from_env()
    assert cfg.model == "claude-haiku-5-5"
    assert cfg.max_turns == 3


def test_options_have_streaming_enabled() -> None:
    opts = build_options(AgentConfig())
    assert opts.include_partial_messages is True
    assert any(t.startswith("mcp__") for t in opts.allowed_tools)


def test_news_tools_are_allowed() -> None:
    opts = build_options(AgentConfig())
    assert "mcp__agent_tools__search_geopolitical_news" in opts.allowed_tools
    assert "mcp__agent_tools__validate_news_events" in opts.allowed_tools


def test_trace_content_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENT_TRACE_CONTENT", raising=False)
    assert AgentConfig.from_env().trace_content is False
    monkeypatch.setenv("AGENT_TRACE_CONTENT", "1")
    assert AgentConfig.from_env().trace_content is True


def test_api_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENT_API_KEYS", raising=False)
    assert AgentConfig.from_env().api_keys == frozenset()
    monkeypatch.setenv("AGENT_API_KEYS", " k1, k2 ,,")
    monkeypatch.setenv("AGENT_MAX_SESSIONS", "3")
    monkeypatch.setenv("AGENT_TURN_TIMEOUT", "12.5")
    monkeypatch.setenv("AGENT_SESSION_TTL", "60")
    cfg = AgentConfig.from_env()
    assert cfg.api_keys == frozenset({"k1", "k2"})
    assert (cfg.max_sessions, cfg.turn_timeout_s, cfg.session_ttl_s) == (3, 12.5, 60.0)


def test_max_turns_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("streaming_agent.config.load_dotenv", lambda: False)  # ignore local .env
    monkeypatch.delenv("AGENT_MAX_TURNS", raising=False)
    assert AgentConfig.from_env().max_turns == 20


def test_max_turns_is_passed_to_sdk() -> None:
    assert build_options(AgentConfig(max_turns=5)).max_turns == 5


@pytest.mark.parametrize("value", ["abc", "0", "-1", "2.5", ""])
def test_invalid_max_turns_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("AGENT_MAX_TURNS", value)
    with pytest.raises(ValueError, match=rf"AGENT_MAX_TURNS.*{value!r}"):
        AgentConfig.from_env()


GRAPH_VARS = (
    "NEO4J_URI",
    "NEO4J_USERNAME",
    "NEO4J_PASSWORD",
    "NEO4J_DATABASE",
    "AGENT_GRAPH_QUERY_TIMEOUT",
    "AGENT_GRAPH_MAX_ROWS",
)


@pytest.fixture
def no_graph_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setattr("streaming_agent.config.load_dotenv", lambda: False)  # ignore local .env
    for var in GRAPH_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_graph_settings_defaults(no_graph_env: pytest.MonkeyPatch) -> None:
    cfg = AgentConfig.from_env()
    assert cfg.neo4j_uri is None
    assert cfg.graph_enabled is False
    assert (cfg.neo4j_username, cfg.neo4j_password, cfg.neo4j_database) == ("neo4j", "", "neo4j")
    assert (cfg.graph_query_timeout_s, cfg.graph_max_rows) == (10.0, 50)


def test_graph_settings_from_env(no_graph_env: pytest.MonkeyPatch) -> None:
    no_graph_env.setenv("NEO4J_URI", "neo4j+s://graph.example.com")
    no_graph_env.setenv("NEO4J_USERNAME", "reader")
    no_graph_env.setenv("NEO4J_PASSWORD", "s3cret")
    no_graph_env.setenv("NEO4J_DATABASE", "retail")
    no_graph_env.setenv("AGENT_GRAPH_QUERY_TIMEOUT", "2.5")
    no_graph_env.setenv("AGENT_GRAPH_MAX_ROWS", "7")
    cfg = AgentConfig.from_env()
    assert cfg.graph_enabled is True
    assert (cfg.neo4j_uri, cfg.neo4j_username, cfg.neo4j_password, cfg.neo4j_database) == (
        "neo4j+s://graph.example.com",
        "reader",
        "s3cret",
        "retail",
    )
    assert (cfg.graph_query_timeout_s, cfg.graph_max_rows) == (2.5, 7)


def test_blank_neo4j_uri_disables_graph(no_graph_env: pytest.MonkeyPatch) -> None:
    no_graph_env.setenv("NEO4J_URI", "  ")
    assert AgentConfig.from_env().graph_enabled is False


@pytest.mark.parametrize("value", ["abc", "0", "-1", "nan", "inf", ""])
def test_invalid_graph_query_timeout_is_rejected(
    no_graph_env: pytest.MonkeyPatch, value: str
) -> None:
    no_graph_env.setenv("AGENT_GRAPH_QUERY_TIMEOUT", value)
    with pytest.raises(ValueError, match=rf"AGENT_GRAPH_QUERY_TIMEOUT.*{value!r}"):
        AgentConfig.from_env()


@pytest.mark.parametrize("value", ["abc", "0", "-1", "2.5", ""])
def test_invalid_graph_max_rows_is_rejected(no_graph_env: pytest.MonkeyPatch, value: str) -> None:
    no_graph_env.setenv("AGENT_GRAPH_MAX_ROWS", value)
    with pytest.raises(ValueError, match=rf"AGENT_GRAPH_MAX_ROWS.*{value!r}"):
        AgentConfig.from_env()


def test_neo4j_password_not_in_repr() -> None:
    assert "s3cret" not in repr(AgentConfig(neo4j_password="s3cret"))


def test_options_without_graph_are_unchanged() -> None:
    cfg = AgentConfig()
    opts = build_options(cfg)
    assert opts.system_prompt == cfg.system_prompt
    assert opts.allowed_tools == [*cfg.allowed_tools, *tools.allowed_tool_names(tools.TOOLS)]
    assert list(opts.mcp_servers) == [tools.SERVER_NAME]


def test_options_with_graph_add_tools_and_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connect(**kwargs: object) -> None:
        raise AssertionError("must connect lazily, not while building options")

    monkeypatch.setattr("langchain_neo4j.Neo4jGraph", no_connect)
    cfg = AgentConfig(neo4j_uri="bolt://graph:7687", graph_max_rows=30)
    opts = build_options(cfg)
    assert "mcp__agent_tools__graph_schema" in opts.allowed_tools
    assert "mcp__agent_tools__graph_query" in opts.allowed_tools
    assert isinstance(opts.system_prompt, str)
    assert opts.system_prompt.startswith(cfg.system_prompt)
    assert "LIMIT (at most 30)" in opts.system_prompt


KNOWLEDGE_VARS = (
    "AGENT_KNOWLEDGE_MODEL",
    "AGENT_KNOWLEDGE_MIN_CONFIDENCE",
    "AGENT_KNOWLEDGE_DATABASE",
    "AGENT_KNOWLEDGE_VOCAB_SIZE",
)


@pytest.fixture
def no_knowledge_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setattr("streaming_agent.config.load_dotenv", lambda: False)  # ignore local .env
    for var in KNOWLEDGE_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_knowledge_settings_defaults(no_knowledge_env: pytest.MonkeyPatch) -> None:
    cfg = AgentConfig.from_env()
    assert cfg.knowledge_model == "claude-haiku-5-5"
    assert cfg.knowledge_min_confidence == 0.6
    assert cfg.knowledge_database == "knowledge"
    assert cfg.knowledge_vocab_size == 100


def test_knowledge_settings_from_env(no_knowledge_env: pytest.MonkeyPatch) -> None:
    no_knowledge_env.setenv("AGENT_KNOWLEDGE_MODEL", "claude-sonnet-5-5")
    no_knowledge_env.setenv("AGENT_KNOWLEDGE_MIN_CONFIDENCE", "0.85")
    no_knowledge_env.setenv("AGENT_KNOWLEDGE_DATABASE", "ontology")
    no_knowledge_env.setenv("AGENT_KNOWLEDGE_VOCAB_SIZE", "25")
    cfg = AgentConfig.from_env()
    assert cfg.knowledge_model == "claude-sonnet-5-5"
    assert cfg.knowledge_min_confidence == 0.85
    assert cfg.knowledge_database == "ontology"
    assert cfg.knowledge_vocab_size == 25


def test_blank_knowledge_model_uses_default(no_knowledge_env: pytest.MonkeyPatch) -> None:
    no_knowledge_env.setenv("AGENT_KNOWLEDGE_MODEL", "  ")
    assert AgentConfig.from_env().knowledge_model == "claude-haiku-5-5"


@pytest.mark.parametrize("value", ["0", "1", "1.0"])
def test_knowledge_min_confidence_bounds_are_accepted(
    no_knowledge_env: pytest.MonkeyPatch, value: str
) -> None:
    no_knowledge_env.setenv("AGENT_KNOWLEDGE_MIN_CONFIDENCE", value)
    assert AgentConfig.from_env().knowledge_min_confidence == float(value)


@pytest.mark.parametrize("value", ["abc", "nan", "inf", "-0.1", "1.5", ""])
def test_invalid_knowledge_min_confidence_is_rejected(
    no_knowledge_env: pytest.MonkeyPatch, value: str
) -> None:
    no_knowledge_env.setenv("AGENT_KNOWLEDGE_MIN_CONFIDENCE", value)
    with pytest.raises(ValueError, match=rf"AGENT_KNOWLEDGE_MIN_CONFIDENCE.*{value!r}"):
        AgentConfig.from_env()


def test_blank_knowledge_database_uses_default(no_knowledge_env: pytest.MonkeyPatch) -> None:
    no_knowledge_env.setenv("AGENT_KNOWLEDGE_DATABASE", "  ")
    assert AgentConfig.from_env().knowledge_database == "knowledge"


@pytest.mark.parametrize("value", ["abc", "0", "-1", "1.5", ""])
def test_invalid_knowledge_vocab_size_is_rejected(
    no_knowledge_env: pytest.MonkeyPatch, value: str
) -> None:
    no_knowledge_env.setenv("AGENT_KNOWLEDGE_VOCAB_SIZE", value)
    with pytest.raises(ValueError, match=rf"AGENT_KNOWLEDGE_VOCAB_SIZE.*{value!r}"):
        AgentConfig.from_env()


PIPELINE_VARS = (
    "AGENT_KNOWLEDGE_ENABLED",
    "AGENT_KNOWLEDGE_QUEUE_SIZE",
    "AGENT_KNOWLEDGE_EXTRACT_TIMEOUT",
    "AGENT_KNOWLEDGE_DRAIN_TIMEOUT",
    "NEO4J_URI",
)


@pytest.fixture
def no_pipeline_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setattr("streaming_agent.config.load_dotenv", lambda: False)  # ignore local .env
    for var in PIPELINE_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_knowledge_pipeline_defaults(no_pipeline_env: pytest.MonkeyPatch) -> None:
    cfg = AgentConfig.from_env()
    assert cfg.knowledge_enabled is False
    assert cfg.knowledge_queue_size == 100
    assert cfg.knowledge_extract_timeout_s == 60.0
    assert cfg.knowledge_drain_timeout_s == 10.0


def test_knowledge_pipeline_settings_from_env(no_pipeline_env: pytest.MonkeyPatch) -> None:
    no_pipeline_env.setenv("NEO4J_URI", "bolt://graph:7687")
    no_pipeline_env.setenv("AGENT_KNOWLEDGE_ENABLED", "1")
    no_pipeline_env.setenv("AGENT_KNOWLEDGE_QUEUE_SIZE", "5")
    no_pipeline_env.setenv("AGENT_KNOWLEDGE_EXTRACT_TIMEOUT", "2.5")
    no_pipeline_env.setenv("AGENT_KNOWLEDGE_DRAIN_TIMEOUT", "0.5")
    cfg = AgentConfig.from_env()
    assert cfg.knowledge_enabled is True
    assert cfg.knowledge_queue_size == 5
    assert cfg.knowledge_extract_timeout_s == 2.5
    assert cfg.knowledge_drain_timeout_s == 0.5


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("true", True),
        ("YES", True),
        (" on ", True),
        ("0", False),
        ("False", False),
        ("no", False),
        ("off", False),
        ("", False),
        ("  ", False),
    ],
)
def test_knowledge_enabled_values(
    no_pipeline_env: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    no_pipeline_env.setenv("NEO4J_URI", "bolt://graph:7687")
    no_pipeline_env.setenv("AGENT_KNOWLEDGE_ENABLED", value)
    assert AgentConfig.from_env().knowledge_enabled is expected


@pytest.mark.parametrize("value", ["2", "enabled", "y"])
def test_invalid_knowledge_enabled_is_rejected(
    no_pipeline_env: pytest.MonkeyPatch, value: str
) -> None:
    no_pipeline_env.setenv("AGENT_KNOWLEDGE_ENABLED", value)
    with pytest.raises(ValueError, match=rf"AGENT_KNOWLEDGE_ENABLED.*{value!r}"):
        AgentConfig.from_env()


def test_knowledge_enabled_without_neo4j_uri_is_off_with_one_warning(
    no_pipeline_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    no_pipeline_env.setenv("AGENT_KNOWLEDGE_ENABLED", "1")
    with caplog.at_level(logging.WARNING, logger="streaming_agent.config"):
        cfg = AgentConfig.from_env()
    assert cfg.knowledge_enabled is False
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert "NEO4J_URI" in caplog.records[0].getMessage()


def test_knowledge_disabled_logs_no_warning(
    no_pipeline_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="streaming_agent.config"):
        AgentConfig.from_env()
    assert caplog.records == []


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("AGENT_KNOWLEDGE_QUEUE_SIZE", "0"),
        ("AGENT_KNOWLEDGE_QUEUE_SIZE", "abc"),
        ("AGENT_KNOWLEDGE_QUEUE_SIZE", "1.5"),
        ("AGENT_KNOWLEDGE_EXTRACT_TIMEOUT", "0"),
        ("AGENT_KNOWLEDGE_EXTRACT_TIMEOUT", "-1"),
        ("AGENT_KNOWLEDGE_EXTRACT_TIMEOUT", "nan"),
        ("AGENT_KNOWLEDGE_DRAIN_TIMEOUT", "0"),
        ("AGENT_KNOWLEDGE_DRAIN_TIMEOUT", "inf"),
        ("AGENT_KNOWLEDGE_DRAIN_TIMEOUT", "soon"),
    ],
)
def test_invalid_knowledge_pipeline_numbers_are_rejected(
    no_pipeline_env: pytest.MonkeyPatch, var: str, value: str
) -> None:
    no_pipeline_env.setenv(var, value)
    with pytest.raises(ValueError, match=rf"{var}.*{value!r}"):
        AgentConfig.from_env()


# ---- knowledge read tools (ITEM-8) -----------------------------------------------------

KNOWLEDGE_TOOLS = (
    "mcp__agent_tools__knowledge_schema",
    "mcp__agent_tools__knowledge_query",
)


@pytest.fixture
def no_tools_env(no_pipeline_env: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    no_pipeline_env.delenv("AGENT_KNOWLEDGE_TOOLS_ENABLED", raising=False)
    return no_pipeline_env


def test_knowledge_tools_off_by_default(no_tools_env: pytest.MonkeyPatch) -> None:
    no_tools_env.setenv("NEO4J_URI", "bolt://graph:7687")
    cfg = AgentConfig.from_env()
    assert cfg.knowledge_tools_enabled is False
    assert cfg.knowledge_tools_active is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1", True), ("TRUE", True), (" on ", True), ("yes", True), ("0", False), ("off", False)],
)
def test_knowledge_tools_enabled_values(
    no_tools_env: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    no_tools_env.setenv("NEO4J_URI", "bolt://graph:7687")
    no_tools_env.setenv("AGENT_KNOWLEDGE_TOOLS_ENABLED", value)
    cfg = AgentConfig.from_env()
    assert cfg.knowledge_tools_enabled is expected
    assert cfg.knowledge_tools_active is expected


@pytest.mark.parametrize("value", ["2", "enabled", "y"])
def test_invalid_knowledge_tools_enabled_is_rejected(
    no_tools_env: pytest.MonkeyPatch, value: str
) -> None:
    no_tools_env.setenv("AGENT_KNOWLEDGE_TOOLS_ENABLED", value)
    with pytest.raises(ValueError, match=rf"AGENT_KNOWLEDGE_TOOLS_ENABLED.*{value!r}"):
        AgentConfig.from_env()


def test_knowledge_tools_independent_of_ingest_pipeline(no_tools_env: pytest.MonkeyPatch) -> None:
    no_tools_env.setenv("NEO4J_URI", "bolt://graph:7687")
    no_tools_env.setenv("AGENT_KNOWLEDGE_TOOLS_ENABLED", "1")
    cfg = AgentConfig.from_env()
    assert (cfg.knowledge_tools_enabled, cfg.knowledge_enabled) == (True, False)


def test_ingest_pipeline_independent_of_knowledge_tools(no_tools_env: pytest.MonkeyPatch) -> None:
    no_tools_env.setenv("NEO4J_URI", "bolt://graph:7687")
    no_tools_env.setenv("AGENT_KNOWLEDGE_ENABLED", "1")
    cfg = AgentConfig.from_env()
    assert (cfg.knowledge_tools_enabled, cfg.knowledge_enabled) == (False, True)


@pytest.mark.parametrize("uri", [None, "  "])
def test_knowledge_tools_without_neo4j_uri_are_off_with_one_warning(
    no_tools_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, uri: str | None
) -> None:
    if uri is not None:
        no_tools_env.setenv("NEO4J_URI", uri)
    no_tools_env.setenv("AGENT_KNOWLEDGE_TOOLS_ENABLED", "1")
    with caplog.at_level(logging.WARNING, logger="streaming_agent.config"):
        cfg = AgentConfig.from_env()
    assert cfg.knowledge_tools_enabled is False
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    message = caplog.records[0].getMessage()
    assert "AGENT_KNOWLEDGE_TOOLS_ENABLED" in message and "NEO4J_URI" in message


def test_both_knowledge_flags_without_neo4j_uri_log_one_warning(
    no_tools_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    no_tools_env.setenv("AGENT_KNOWLEDGE_ENABLED", "1")
    no_tools_env.setenv("AGENT_KNOWLEDGE_TOOLS_ENABLED", "1")
    with caplog.at_level(logging.WARNING, logger="streaming_agent.config"):
        cfg = AgentConfig.from_env()
    assert (cfg.knowledge_enabled, cfg.knowledge_tools_enabled) == (False, False)
    (record,) = caplog.records
    message = record.getMessage()
    assert "AGENT_KNOWLEDGE_ENABLED" in message
    assert "AGENT_KNOWLEDGE_TOOLS_ENABLED" in message
    assert "NEO4J_URI" in message


def test_knowledge_tools_need_neo4j_uri_even_when_set_directly() -> None:
    assert AgentConfig(knowledge_tools_enabled=True).knowledge_tools_active is False


@pytest.mark.parametrize(
    "cfg",
    [
        AgentConfig(),
        AgentConfig(neo4j_uri="bolt://graph:7687"),
        AgentConfig(knowledge_tools_enabled=True),
    ],
)
def test_options_without_knowledge_tools_have_no_tools_or_guidance(cfg: AgentConfig) -> None:
    opts = build_options(cfg)
    assert not set(KNOWLEDGE_TOOLS) & set(opts.allowed_tools)
    assert "knowledge_schema" not in str(opts.system_prompt)


def test_options_with_knowledge_tools_add_tools_and_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_connect(**kwargs: object) -> None:
        raise AssertionError("must connect lazily, not while building options")

    monkeypatch.setattr("langchain_neo4j.Neo4jGraph", no_connect)
    cfg = AgentConfig(
        neo4j_uri="bolt://graph:7687", graph_max_rows=30, knowledge_tools_enabled=True
    )
    opts = build_options(cfg)
    assert set(KNOWLEDGE_TOOLS) <= set(opts.allowed_tools)
    assert isinstance(opts.system_prompt, str)
    assert opts.system_prompt.endswith(knowledge_reader.prompt_guidance(30))


def test_options_keep_graph_tools_and_guidance_with_knowledge_tools() -> None:
    graph_only = build_options(AgentConfig(neo4j_uri="bolt://graph:7687"))
    both = build_options(AgentConfig(neo4j_uri="bolt://graph:7687", knowledge_tools_enabled=True))
    assert both.allowed_tools[: len(graph_only.allowed_tools)] == graph_only.allowed_tools
    assert isinstance(both.system_prompt, str) and isinstance(graph_only.system_prompt, str)
    assert both.system_prompt == (
        graph_only.system_prompt + "\n\n" + knowledge_reader.prompt_guidance(50)
    )
