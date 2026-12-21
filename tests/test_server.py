import asyncio
import json
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from claude_agent_sdk import CLIConnectionError

from agent_fakes import BLOCK, FakeClient, RecordingSink, assistant, delta, result, success_turn
from streaming_agent.config import AgentConfig
from streaming_agent.core import agent as agent_module
from streaming_agent.core.sessions import SessionManager
from streaming_agent.events import (
    AgentEvent,
    LlmError,
    TextDelta,
    ToolCallFinished,
    TurnFinished,
)
from streaming_agent.interfaces import server as server_module
from streaming_agent.interfaces.server import ChatResponse, create_app
from streaming_agent.knowledge.extractor import Exchange
from streaming_agent.knowledge.model import Extraction
from streaming_agent.knowledge.store import TurnSource, UpsertResult
from streaming_agent.knowledge.worker import KnowledgeWorker, TurnRecord

Script = Callable[[str], AsyncIterator[AgentEvent]]


def _done(result: str | None = "It is 5.", **kw: Any) -> TurnFinished:
    args: dict[str, Any] = {
        "is_error": False,
        "num_turns": 2,
        "cost_usd": 0.01,
        "session_id": "s",
        "result": result,
    }
    return TurnFinished(**(args | kw))


async def happy(prompt: str) -> AsyncIterator[AgentEvent]:
    yield TextDelta("Let me add. ")
    yield ToolCallFinished("mcp__agent_tools__add", {"a": 2, "b": 3})
    yield TextDelta("It is 5.")
    yield _done()


class FakeAgent:
    def __init__(self, script: Script) -> None:
        self.script = script
        self.prompts: list[str] = []
        self.closed = False

    async def __aenter__(self) -> "FakeAgent":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.closed = True

    def send(self, prompt: str) -> AsyncIterator[AgentEvent]:
        self.prompts.append(prompt)
        return self.script(prompt)


class Harness:
    def __init__(self, script: Script = happy, **cfg: Any) -> None:
        self.script = script
        self.agents: list[FakeAgent] = []
        config = AgentConfig(**cfg)
        self.manager = SessionManager(config, agent_factory=self._factory)
        app = create_app(config, manager=self.manager)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")

    def _factory(self, _: AgentConfig) -> FakeAgent:
        agent = FakeAgent(lambda p: self.script(p))
        self.agents.append(agent)
        return agent

    async def session(self, **headers: str) -> str:
        r = await self.client.post("/sessions", headers=headers)
        assert r.status_code == 201, r.text
        return str(r.json()["session_id"])

    async def send(self, sid: str, message: str = "add 2 and 3", **kw: Any) -> httpx.Response:
        return await self.client.post(f"/sessions/{sid}/messages", json={"message": message}, **kw)


def _envelope(r: httpx.Response) -> ChatResponse:
    return ChatResponse.model_validate(r.json())


async def test_happy_path() -> None:
    h = Harness()
    r = await h.send(await h.session())
    assert r.status_code == 200
    body = _envelope(r)
    assert body.message == "It is 5."
    assert body.error is False and body.error_source is None
    assert body.stop_reason is None
    assert [(t.name, t.input) for t in body.tool_calls] == [
        ("mcp__agent_tools__add", {"a": 2, "b": 3})
    ]
    assert body.num_turns == 2 and body.cost_usd == 0.01


async def test_message_falls_back_to_streamed_text() -> None:
    async def no_result(prompt: str) -> AsyncIterator[AgentEvent]:
        yield TextDelta("Hel")
        yield TextDelta("lo")
        yield _done(result=None)

    h = Harness(no_result)
    assert _envelope(await h.send(await h.session())).message == "Hello"


async def test_multi_turn_reuses_session_agent() -> None:
    h = Harness()
    sid = await h.session()
    await h.send(sid, "first")
    await h.send(sid, "second")
    assert len(h.agents) == 1
    assert h.agents[0].prompts == ["first", "second"]


@pytest.mark.parametrize(
    ("events", "detail"),
    [
        (
            [_done(result=None, is_error=True, error_detail="error_during_execution")],
            "error_during_execution",
        ),
        ([LlmError("rate_limit"), _done(result="API Error")], "rate_limit"),
    ],
)
async def test_llm_errors(events: list[AgentEvent], detail: str) -> None:
    async def script(prompt: str) -> AsyncIterator[AgentEvent]:
        for e in events:
            yield e

    h = Harness(script)
    sid = await h.session()
    r = await h.send(sid)
    assert r.status_code == 502
    body = _envelope(r)
    assert body.error is True and body.error_source == "llm"
    assert body.message is None
    assert detail in (body.error_detail or "")
    assert len(h.manager) == 1  # the session survives model errors


async def test_backend_error_discards_session() -> None:
    async def broken(prompt: str) -> AsyncIterator[AgentEvent]:
        yield TextDelta("partial")
        raise CLIConnectionError("cli died")

    h = Harness(broken)
    sid = await h.session()
    r = await h.send(sid)
    assert r.status_code == 500
    body = _envelope(r)
    assert body.error_source == "backend"
    assert body.error_detail == "agent backend error (CLIConnectionError)"
    assert (await h.send(sid)).status_code == 404


async def test_turn_timeout() -> None:
    async def slow(prompt: str) -> AsyncIterator[AgentEvent]:
        await asyncio.sleep(5)
        yield _done()

    h = Harness(slow, turn_timeout_s=0.05)
    r = await h.send(await h.session())
    assert r.status_code == 504
    assert _envelope(r).error_source == "backend"


async def test_concurrent_send_is_rejected() -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def blocking(prompt: str) -> AsyncIterator[AgentEvent]:
        started.set()
        await release.wait()
        yield _done()

    h = Harness(blocking)
    sid = await h.session()
    first = asyncio.create_task(h.send(sid))
    await started.wait()
    r = await h.send(sid)
    assert r.status_code == 409
    assert _envelope(r).error_source == "client"
    release.set()
    assert (await first).status_code == 200


async def test_client_errors_use_envelope() -> None:
    h = Harness()
    r = await h.send("nope")
    assert r.status_code == 404
    assert _envelope(r).error_source == "client"

    r = await h.send(await h.session(), "   ")
    assert r.status_code == 422
    assert _envelope(r).error is True


async def test_session_limit() -> None:
    h = Harness(max_sessions=1)
    await h.session()
    r = await h.client.post("/sessions")
    assert r.status_code == 503
    assert _envelope(r).error_source == "client"


async def test_delete_session() -> None:
    h = Harness()
    sid = await h.session()
    assert (await h.client.delete(f"/sessions/{sid}")).status_code == 204
    assert h.agents[0].closed
    assert (await h.client.delete(f"/sessions/{sid}")).status_code == 404


async def test_api_key_auth() -> None:
    h = Harness(api_keys=frozenset({"k1"}))
    r = await h.client.post("/sessions")
    assert r.status_code == 401
    assert _envelope(r).error_source == "client"
    assert (await h.client.post("/sessions", headers={"X-API-Key": "bad"})).status_code == 401
    sid = await h.session(**{"X-API-Key": "k1"})
    assert (await h.send(sid)).status_code == 401
    assert (await h.send(sid, headers={"X-API-Key": "k1"})).status_code == 200
    assert (await h.client.get("/health")).status_code == 200


def _parse_sse(text: str) -> list[tuple[str, Any]]:
    events = []
    for chunk in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in chunk.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


async def test_sse_stream() -> None:
    h = Harness()
    r = await h.send(await h.session(), headers={"Accept": "text/event-stream"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(r.text)
    assert [name for name, _ in events] == ["text", "tool_call", "text", "result"]
    assert events[1][1] == {"name": "mcp__agent_tools__add", "input": {"a": 2, "b": 3}}
    final = ChatResponse.model_validate(events[-1][1])
    assert final.message == "It is 5." and final.error is False


async def test_sse_reports_backend_error_in_result() -> None:
    async def broken(prompt: str) -> AsyncIterator[AgentEvent]:
        raise CLIConnectionError("cli died")
        yield

    h = Harness(broken)
    sid = await h.session()
    r = await h.send(sid, headers={"Accept": "text/event-stream"})
    ((name, data),) = _parse_sse(r.text)
    assert name == "result"
    assert data["error"] is True and data["error_source"] == "backend"
    assert len(h.manager) == 0


def _max_turns_done() -> TurnFinished:
    return _done(
        result=None,
        is_error=True,
        error_detail="error_max_turns",
        max_turns_reached=True,
        num_turns=4,
    )


async def capped_with_text(prompt: str) -> AsyncIterator[AgentEvent]:
    yield TextDelta("Searching. ")
    yield ToolCallFinished("mcp__agent_tools__add", {"a": 1, "b": 1})
    yield TextDelta("Still working")
    yield _max_turns_done()


async def capped_without_text(prompt: str) -> AsyncIterator[AgentEvent]:
    yield ToolCallFinished("mcp__agent_tools__add", {"a": 1, "b": 1})
    yield _max_turns_done()


async def test_max_turns_returns_partial_text_as_success() -> None:
    h = Harness(capped_with_text, max_turns=3)
    r = await h.send(await h.session())
    assert r.status_code == 200
    body = _envelope(r)
    assert body.error is False and body.error_source is None and body.error_detail is None
    assert body.message == "Searching. Still working"
    assert body.stop_reason == "max_turns"
    assert body.num_turns == 4
    assert [t.name for t in body.tool_calls] == ["mcp__agent_tools__add"]


async def test_max_turns_without_text_returns_fallback_notice() -> None:
    h = Harness(capped_without_text, max_turns=3)
    body = _envelope(await h.send(await h.session()))
    assert body.message == "Stopped after reaching the maximum of 3 turns."
    assert body.stop_reason == "max_turns"
    assert body.error is False


async def test_max_turns_keeps_session_usable() -> None:
    scripts = iter([capped_with_text, happy])
    h = Harness(lambda p: next(scripts)(p), max_turns=3)
    sid = await h.session()
    assert (await h.send(sid)).status_code == 200
    r = await h.send(sid)
    assert r.status_code == 200
    body = _envelope(r)
    assert body.message == "It is 5." and body.stop_reason is None
    assert len(h.agents) == 1 and len(h.manager) == 1


async def test_max_turns_with_model_error_is_still_an_llm_error() -> None:
    async def script(prompt: str) -> AsyncIterator[AgentEvent]:
        yield LlmError("server_error")
        yield _max_turns_done()

    h = Harness(script, max_turns=3)
    r = await h.send(await h.session())
    assert r.status_code == 502
    assert _envelope(r).error_source == "llm"


async def test_sse_max_turns_result() -> None:
    h = Harness(capped_with_text, max_turns=3)
    sid = await h.session()
    r = await h.send(sid, headers={"Accept": "text/event-stream"})
    assert r.status_code == 200
    events = _parse_sse(r.text)
    assert [name for name, _ in events] == ["text", "tool_call", "text", "result"]
    final = ChatResponse.model_validate(events[-1][1])
    assert final.error is False and final.error_source is None
    assert final.message == "Searching. Still working"
    assert final.stop_reason == "max_turns"
    assert len(h.manager) == 1


async def test_sse_max_turns_fallback_notice() -> None:
    h = Harness(capped_without_text, max_turns=7)
    r = await h.send(await h.session(), headers={"Accept": "text/event-stream"})
    final = ChatResponse.model_validate(_parse_sse(r.text)[-1][1])
    assert final.message == "Stopped after reaching the maximum of 7 turns."
    assert final.stop_reason == "max_turns"


async def test_sse_max_turns_keeps_session_usable() -> None:
    scripts = iter([capped_with_text, happy])
    h = Harness(lambda p: next(scripts)(p), max_turns=3)
    sid = await h.session()
    sse_headers = {"Accept": "text/event-stream"}
    first = ChatResponse.model_validate(
        _parse_sse((await h.send(sid, headers=sse_headers)).text)[-1][1]
    )
    assert first.stop_reason == "max_turns"
    r = await h.send(sid, headers=sse_headers)
    assert r.status_code == 200
    second = ChatResponse.model_validate(_parse_sse(r.text)[-1][1])
    assert second.error is False and second.message == "It is 5." and second.stop_reason is None
    assert len(h.agents) == 1 and len(h.manager) == 1


# ---- knowledge pipeline wiring (ITEM-7) --------------------------------------------------


T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


class PipelineFakes:
    """Fake extractor + store for a real KnowledgeWorker built by the lifespan."""

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.upserts: list[TurnSource] = []

    async def extract(self, exchange: Exchange, **_: Any) -> Extraction:
        return Extraction()

    async def vocabulary(self, limit: int) -> tuple[list[Any], list[Any]]:
        return [], []

    async def upsert(self, extraction: Extraction, source: TurnSource) -> UpsertResult:
        self.upserts.append(source)
        return UpsertResult()

    async def close(self) -> None:
        self.events.append("store closed")


class ClosingAgent(FakeAgent):
    def __init__(self, events: list[str]) -> None:
        super().__init__(happy)
        self.events = events

    async def __aexit__(self, *exc: Any) -> None:
        self.events.append("agent closed")


@pytest.fixture
def no_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "setup_tracing", lambda: None)


@pytest.mark.usefixtures("no_tracing")
async def test_lifespan_creates_no_worker_when_disabled() -> None:
    config = AgentConfig()
    manager = SessionManager(config, agent_factory=lambda c: FakeAgent(happy))
    app = create_app(config, manager=manager)
    async with app.router.lifespan_context(app):
        assert manager.knowledge is None
    assert manager.knowledge is None


@pytest.mark.usefixtures("no_tracing")
async def test_lifespan_starts_attaches_and_stops_worker_after_sessions() -> None:
    events: list[str] = []
    fakes = PipelineFakes(events)
    config = AgentConfig(knowledge_drain_timeout_s=5.0)
    worker = KnowledgeWorker(fakes, fakes, vocab_size=1, extract_timeout_s=5.0, queue_size=5)
    manager = SessionManager(config, agent_factory=lambda c, **kw: ClosingAgent(events))
    app = create_app(config, manager=manager, knowledge_factory=lambda c: worker)
    async with app.router.lifespan_context(app):
        assert manager.knowledge is worker
        await manager.create()
        worker.submit(TurnRecord(session_id="s", turn=0, user_text="q", assistant_text="a", ts=T0))
    assert events == ["agent closed", "store closed"]  # close_all() first, then drain + close
    assert [s.turn for s in fakes.upserts] == [0]  # queued record drained on shutdown
    assert manager.knowledge is None


class AgentHarness:
    """REST app over real StreamingAgents (fake SDK client) with a recording knowledge sink."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *turns: list[Any], **cfg: Any) -> None:
        self.clients: list[FakeClient] = []
        self.turns = list(turns)
        monkeypatch.setattr(agent_module, "ClaudeSDKClient", self._client)
        self.sink = RecordingSink()
        config = AgentConfig(**cfg)
        manager = SessionManager(config, knowledge=self.sink)
        app = create_app(config, manager=manager)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")

    def _client(self, options: Any) -> FakeClient:
        client = FakeClient(*self.turns)
        self.clients.append(client)
        return client

    async def session(self) -> str:
        r = await self.client.post("/sessions")
        assert r.status_code == 201, r.text
        return str(r.json()["session_id"])

    async def send(self, sid: str, **kw: Any) -> httpx.Response:
        return await self.client.post(f"/sessions/{sid}/messages", json={"message": "q"}, **kw)


async def test_rest_records_use_session_ids_and_turn_indexes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = AgentHarness(monkeypatch, success_turn(), success_turn())
    first, second = await h.session(), await h.session()
    assert (await h.send(first)).status_code == 200
    assert (await h.send(first, headers={"Accept": "text/event-stream"})).status_code == 200
    assert (await h.send(second)).status_code == 200
    assert [(r.session_id, r.turn) for r in h.sink.records] == [(first, 0), (first, 1), (second, 0)]


async def test_rest_response_unchanged_with_knowledge_on(monkeypatch: pytest.MonkeyPatch) -> None:
    h = AgentHarness(monkeypatch, success_turn())
    sid = await h.session()
    body = _envelope(await h.send(sid))
    assert body == ChatResponse(
        session_id=sid, message="Paris is the capital of France.", num_turns=1
    )


async def test_timed_out_turn_submits_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    h = AgentHarness(monkeypatch, [delta("Par"), BLOCK, result()], turn_timeout_s=0)
    r = await h.send(await h.session())
    assert r.status_code == 504
    assert h.sink.records == []


async def test_model_error_turn_submits_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    turn = [delta("Par"), assistant("Par", error="rate_limit"), result("Par")]
    h = AgentHarness(monkeypatch, turn)
    r = await h.send(await h.session())
    assert r.status_code == 502
    assert h.sink.records == []


# ---- ITEM-8 AC7: an unavailable knowledge database doesn't fail the turn -----------------


async def knowledge_unavailable(prompt: str) -> AsyncIterator[AgentEvent]:
    yield ToolCallFinished("mcp__agent_tools__knowledge_schema", {})
    yield TextDelta("The knowledge database is unavailable right now.")
    yield _done(result="The knowledge database is unavailable right now.")


async def test_unavailable_knowledge_tool_still_returns_200_and_keeps_session() -> None:
    h = Harness(knowledge_unavailable, neo4j_uri="bolt://graph:7687", knowledge_tools_enabled=True)
    sid = await h.session()
    r = await h.send(sid, message="Where does Ana work?")
    assert r.status_code == 200
    body = _envelope(r)
    assert body.error is False and body.stop_reason is None
    assert body.message == "The knowledge database is unavailable right now."
    assert [t.name for t in body.tool_calls] == ["mcp__agent_tools__knowledge_schema"]
    assert len(h.manager) == 1
