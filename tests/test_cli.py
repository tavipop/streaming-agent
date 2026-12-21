from collections.abc import AsyncIterator
from typing import Any

import pytest

from streaming_agent.config import AgentConfig
from streaming_agent.events import AgentEvent, TurnFinished
from streaming_agent.interfaces import cli
from streaming_agent.interfaces.cli import render


def _finished(**kw: Any) -> TurnFinished:
    args: dict[str, Any] = {
        "is_error": False,
        "num_turns": 2,
        "cost_usd": 0.5,
        "session_id": "s",
    }
    return TurnFinished(**(args | kw))


def test_render_normal_turn(capsys: pytest.CaptureFixture[str]) -> None:
    render(_finished())
    out = capsys.readouterr().out
    assert "[done · 2 turn(s), $0.5000]" in out


def test_render_max_turns_reached(capsys: pytest.CaptureFixture[str]) -> None:
    render(_finished(is_error=True, num_turns=4, max_turns_reached=True))
    out = capsys.readouterr().out
    assert "[stopped: reached max turns · 4 turn(s), $0.5000]" in out
    assert "error" not in out


def test_render_error_turn(capsys: pytest.CaptureFixture[str]) -> None:
    render(_finished(is_error=True, cost_usd=None))
    assert "[error · 2 turn(s)]" in capsys.readouterr().out


# ---- REPL wiring of the knowledge pipeline (ITEM-7) ---------------------------------------


class FakeWorker:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def start(self) -> None:
        self.events.append("worker started")

    def submit(self, record: Any) -> None:
        return None

    async def stop(self, drain_timeout_s: float) -> None:
        self.events.append(f"worker stopped {drain_timeout_s:g}")


class FakeAgent:
    def __init__(self, events: list[str], config: AgentConfig, **kwargs: Any) -> None:
        self.events = events
        self.kwargs = kwargs
        events.append("agent created")

    async def __aenter__(self) -> "FakeAgent":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.events.append("agent closed")

    async def send(self, prompt: str) -> AsyncIterator[AgentEvent]:
        if prompt == "explode":
            raise RuntimeError("boom")
        yield _finished()


class Repl:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *prompts: str, knowledge: bool) -> None:
        self.events: list[str] = []
        self.agents: list[FakeAgent] = []
        self.worker = FakeWorker(self.events) if knowledge else None
        config = AgentConfig(knowledge_drain_timeout_s=3.0)
        lines = iter(prompts)

        def read(_: str) -> str:
            try:
                return next(lines)
            except StopIteration:
                raise EOFError from None

        def make_agent(config: AgentConfig, **kwargs: Any) -> FakeAgent:
            agent = FakeAgent(self.events, config, **kwargs)
            self.agents.append(agent)
            return agent

        monkeypatch.setattr(AgentConfig, "from_env", classmethod(lambda cls: config))
        monkeypatch.setattr(cli, "StreamingAgent", make_agent)
        monkeypatch.setattr(cli, "build_worker", lambda config: self.worker)
        monkeypatch.setattr("builtins.input", read)


async def test_repl_without_knowledge_passes_no_sink(monkeypatch: pytest.MonkeyPatch) -> None:
    repl = Repl(monkeypatch, "hello", knowledge=False)
    await cli.repl()
    assert repl.agents[0].kwargs == {"knowledge": None}
    assert repl.events == ["agent created", "agent closed"]


async def test_repl_starts_worker_passes_it_and_drains_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repl = Repl(monkeypatch, "hello", knowledge=True)
    await cli.repl()
    assert repl.agents[0].kwargs == {"knowledge": repl.worker}
    assert repl.events == ["worker started", "agent created", "agent closed", "worker stopped 3"]


async def test_repl_stops_worker_when_a_turn_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    repl = Repl(monkeypatch, "explode", knowledge=True)
    with pytest.raises(RuntimeError):
        await cli.repl()
    assert repl.events[-1] == "worker stopped 3"
