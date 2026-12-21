"""Configuration, loaded from environment variables (and .env if present)."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import cast, get_args

from claude_agent_sdk import PermissionMode
from dotenv import load_dotenv

log = logging.getLogger(__name__)

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise assistant. Use the tools available to you when they help "
    "answer the user's question.\n\n"
    "When asked for geopolitical news: call search_geopolitical_news (several focused queries "
    "if useful), group the articles into distinct events, then call validate_news_events and "
    "fix any errors it reports. Reply with ONLY the validated JSON array of objects with "
    "event_date, event_summary, details and references - no prose, no code fences."
)


@dataclass(frozen=True)
class AgentConfig:
    model: str = "claude-sonnet-5-5"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_turns: int = 20
    # Built-in Claude Code tools the agent may use without asking. Custom tools from
    # tools/registry.py are added automatically. Keep this list tight; widen it deliberately.
    allowed_tools: list[str] = field(default_factory=lambda: ["Read", "Glob", "Grep"])
    permission_mode: PermissionMode = "default"
    # Record prompts, model output and tool I/O in traces (metadata only when False).
    trace_content: bool = False
    # REST API (interfaces/server.py): session lifetime/limits, per-turn timeout and accepted
    # API keys (empty = auth off, local dev only).
    session_ttl_s: float = 1800.0
    max_sessions: int = 20
    turn_timeout_s: float = 300.0
    api_keys: frozenset[str] = frozenset()
    # Neo4j retail graph (integrations/graph.py). neo4j_uri=None disables the graph tools entirely.
    neo4j_uri: str | None = None
    neo4j_username: str = "neo4j"
    neo4j_password: str = field(default="", repr=False)
    neo4j_database: str = "neo4j"
    graph_query_timeout_s: float = 10.0
    graph_max_rows: int = 50
    # Knowledge extraction (knowledge/extractor.py): a separate structured-output Claude call per
    # exchange. Relations below the minimum confidence (0-1) are dropped.
    knowledge_model: str = "claude-haiku-5-5"
    knowledge_min_confidence: float = 0.6
    # Knowledge store (knowledge/store.py): write-enabled Neo4j database on the NEO4J_* server and
    # the number of classes / relation types offered to the extractor as vocabulary.
    knowledge_database: str = "knowledge"
    knowledge_vocab_size: int = 100
    # Knowledge pipeline (knowledge/worker.py): background extraction of every successful turn.
    # Only on when enabled and NEO4J_URI is set; drain timeout applies on shutdown.
    knowledge_enabled: bool = False
    knowledge_queue_size: int = 100
    knowledge_extract_timeout_s: float = 60.0
    knowledge_drain_timeout_s: float = 10.0
    # Knowledge read tools (knowledge/reader.py): knowledge_schema / knowledge_query plus prompt
    # guidance. Independent of the ingest pipeline; only active when NEO4J_URI is set too.
    knowledge_tools_enabled: bool = False

    @property
    def graph_enabled(self) -> bool:
        return self.neo4j_uri is not None

    @property
    def knowledge_tools_active(self) -> bool:
        return self.knowledge_tools_enabled and self.neo4j_uri is not None

    @classmethod
    def from_env(cls) -> AgentConfig:
        load_dotenv()
        defaults = cls()
        mode = os.getenv("AGENT_PERMISSION_MODE", defaults.permission_mode)
        valid = get_args(PermissionMode)
        if mode not in valid:
            raise ValueError(f"AGENT_PERMISSION_MODE must be one of {valid}, got {mode!r}")
        neo4j_uri = os.getenv("NEO4J_URI", "").strip() or None
        knowledge_enabled = _bool("AGENT_KNOWLEDGE_ENABLED", defaults.knowledge_enabled)
        knowledge_tools_enabled = _bool(
            "AGENT_KNOWLEDGE_TOOLS_ENABLED", defaults.knowledge_tools_enabled
        )
        if neo4j_uri is None:
            flags = [
                name
                for name, on in (
                    ("AGENT_KNOWLEDGE_ENABLED", knowledge_enabled),
                    ("AGENT_KNOWLEDGE_TOOLS_ENABLED", knowledge_tools_enabled),
                )
                if on
            ]
            if flags:
                log.warning("%s set but NEO4J_URI is not: knowledge stays off", " and ".join(flags))
            knowledge_enabled = knowledge_tools_enabled = False
        return cls(
            model=os.getenv("AGENT_MODEL", defaults.model),
            system_prompt=os.getenv("AGENT_SYSTEM_PROMPT", defaults.system_prompt),
            max_turns=_positive_int("AGENT_MAX_TURNS", defaults.max_turns),
            permission_mode=cast(PermissionMode, mode),
            trace_content=os.getenv("AGENT_TRACE_CONTENT", "0") == "1",
            session_ttl_s=float(os.getenv("AGENT_SESSION_TTL", str(defaults.session_ttl_s))),
            max_sessions=int(os.getenv("AGENT_MAX_SESSIONS", str(defaults.max_sessions))),
            turn_timeout_s=float(os.getenv("AGENT_TURN_TIMEOUT", str(defaults.turn_timeout_s))),
            api_keys=frozenset(
                k.strip() for k in os.getenv("AGENT_API_KEYS", "").split(",") if k.strip()
            ),
            neo4j_uri=neo4j_uri,
            neo4j_username=os.getenv("NEO4J_USERNAME", defaults.neo4j_username),
            neo4j_password=os.getenv("NEO4J_PASSWORD", defaults.neo4j_password),
            neo4j_database=os.getenv("NEO4J_DATABASE", defaults.neo4j_database),
            graph_query_timeout_s=_positive_float(
                "AGENT_GRAPH_QUERY_TIMEOUT", defaults.graph_query_timeout_s
            ),
            graph_max_rows=_positive_int("AGENT_GRAPH_MAX_ROWS", defaults.graph_max_rows),
            knowledge_model=os.getenv("AGENT_KNOWLEDGE_MODEL", "").strip()
            or defaults.knowledge_model,
            knowledge_min_confidence=_unit_float(
                "AGENT_KNOWLEDGE_MIN_CONFIDENCE", defaults.knowledge_min_confidence
            ),
            knowledge_database=os.getenv("AGENT_KNOWLEDGE_DATABASE", "").strip()
            or defaults.knowledge_database,
            knowledge_vocab_size=_positive_int(
                "AGENT_KNOWLEDGE_VOCAB_SIZE", defaults.knowledge_vocab_size
            ),
            knowledge_enabled=knowledge_enabled,
            knowledge_tools_enabled=knowledge_tools_enabled,
            knowledge_queue_size=_positive_int(
                "AGENT_KNOWLEDGE_QUEUE_SIZE", defaults.knowledge_queue_size
            ),
            knowledge_extract_timeout_s=_positive_float(
                "AGENT_KNOWLEDGE_EXTRACT_TIMEOUT", defaults.knowledge_extract_timeout_s
            ),
            knowledge_drain_timeout_s=_positive_float(
                "AGENT_KNOWLEDGE_DRAIN_TIMEOUT", defaults.knowledge_drain_timeout_s
            ),
        )


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "")
    value = raw.strip().lower()
    if not value:
        return default
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{name} must be one of 1/0/true/false/yes/no/on/off, got {raw!r}")


def _positive_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number, got {raw!r}")
    return value


def _unit_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a number between 0 and 1, got {raw!r}")
    return value


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value
