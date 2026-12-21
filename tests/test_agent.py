"""Offline StreamingAgent tests: a scripted fake ClaudeSDKClient, never a real CLI process."""

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    CLIConnectionError,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_fakes import BLOCK, FakeClient, RecordingSink, assistant, delta, result, success_turn
from streaming_agent.config import AgentConfig
from streaming_agent.core import agent as agent_module
from streaming_agent.core.agent import StreamingAgent, build_options
from streaming_agent.events import AgentEvent, TextDelta, TurnFinished


def _agent(
    monkeypatch: pytest.MonkeyPatch,
    *turns: list[Any],
    sink: RecordingSink | None = None,
    session_id: str | None = "sess-1",
) -> tuple[StreamingAgent, FakeClient]:
    client = FakeClient(*turns)
    monkeypatch.setattr(agent_module, "ClaudeSDKClient", lambda options: client)
    return StreamingAgent(AgentConfig(), knowledge=sink, session_id=session_id), client


async def _send(
    agent: StreamingAgent, prompt: str = "What is the capital of France?"
) -> list[AgentEvent]:
    return [event async for event in agent.send(prompt)]


# ---- AC3: one record per successful turn -------------------------------------------------


async def test_successful_turn_submits_one_record(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, success_turn(), sink=sink)
    await _send(agent)
    (record,) = sink.records
    assert record.session_id == "sess-1"
    assert record.turn == 0
    assert record.user_text == "What is the capital of France?"
    assert record.assistant_text == "Paris is the capital of France."
    assert record.ts.utcoffset() is not None


async def test_record_text_not_duplicated_by_assistant_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = RecordingSink()
    turn = [delta("Hello "), delta("there."), assistant("Hello there."), result(None)]
    agent, _ = _agent(monkeypatch, turn, sink=sink)
    await _send(agent)
    assert sink.records[0].assistant_text == "Hello there."


async def test_record_uses_result_text_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    turn = [delta("Let me check. "), assistant("Let me check. "), delta("Paris."), result("Paris.")]
    agent, _ = _agent(monkeypatch, turn, sink=sink)
    await _send(agent)
    assert sink.records[0].assistant_text == "Paris."


async def test_events_unchanged_with_and_without_sink(monkeypatch: pytest.MonkeyPatch) -> None:
    plain, _ = _agent(monkeypatch, success_turn())
    with_sink, _ = _agent(monkeypatch, success_turn(), sink=RecordingSink())
    assert await _send(plain) == await _send(with_sink)


async def test_record_links_turn_span_when_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", lambda name: provider.get_tracer(name))
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, success_turn(), sink=sink)
    await _send(agent)
    (turn_span,) = exporter.get_finished_spans()
    assert sink.records[0].trace_link == turn_span.context


async def test_record_has_no_link_without_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, success_turn(), sink=sink)
    await _send(agent)
    assert sink.records[0].trace_link is None


# ---- AC4: nothing for failed / cancelled / interrupted turns -----------------------------


async def test_no_record_when_send_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, [delta("Par"), CLIConnectionError("gone")], sink=sink)
    with pytest.raises(CLIConnectionError):
        await _send(agent)
    assert sink.records == []


async def test_no_record_when_stream_closed_early(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, success_turn(), sink=sink)
    stream = agent.send("hi")
    assert isinstance(stream, AsyncGenerator)
    assert isinstance(await anext(stream), TextDelta)
    await stream.aclose()
    assert sink.records == []


async def test_no_record_when_turn_is_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, [delta("Par"), BLOCK, result()], sink=sink)
    first_event = asyncio.Event()

    async def consume() -> None:
        async for _ in agent.send("hi"):
            first_event.set()

    task = asyncio.create_task(consume())
    await first_event.wait()
    await asyncio.sleep(0)  # let the turn reach the blocked stream
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sink.records == []


async def test_no_record_on_llm_error(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    turn = [delta("Par"), assistant("Par", error="rate_limit"), result("Par")]
    agent, _ = _agent(monkeypatch, turn, sink=sink)
    await _send(agent)
    assert sink.records == []


async def test_no_record_on_error_result(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    turn = [delta("Par"), result(None, is_error=True, subtype="error_during_execution")]
    agent, _ = _agent(monkeypatch, turn, sink=sink)
    await _send(agent)
    assert sink.records == []


async def test_no_record_without_turn_finished(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, [delta("Paris.")], sink=sink)
    await _send(agent)
    assert sink.records == []


async def test_no_record_when_result_reports_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    turn = [delta("Par"), result("Par", terminal_reason="aborted_streaming")]
    agent, _ = _agent(monkeypatch, turn, sink=sink)
    await _send(agent)
    assert sink.records == []


async def test_no_record_after_interrupt_call(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, client = _agent(monkeypatch, success_turn(), sink=sink)
    async for _ in agent.send("hi"):
        await agent.interrupt()
    assert client.interrupted
    assert sink.records == []


async def test_interrupt_does_not_affect_the_next_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, success_turn(), success_turn(), sink=sink)
    async for _ in agent.send("first"):
        await agent.interrupt()
    await _send(agent, "second")
    assert [(r.turn, r.user_text) for r in sink.records] == [(1, "second")]


def _max_turns(text: str | None) -> Any:
    return result(text, is_error=True, subtype="error_max_turns", terminal_reason="max_turns")


async def test_max_turns_with_text_is_submitted(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, [delta("Partial answer."), _max_turns(None)], sink=sink)
    events = await _send(agent)
    assert isinstance(events[-1], TurnFinished) and events[-1].max_turns_reached
    assert sink.records[0].assistant_text == "Partial answer."


async def test_max_turns_with_empty_result_falls_back_to_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, [delta("Partial."), _max_turns("")], sink=sink)
    await _send(agent)
    assert sink.records[0].assistant_text == "Partial."


async def test_max_turns_without_text_is_not_submitted(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, [_max_turns(None)], sink=sink)
    await _send(agent)
    assert sink.records == []


# ---- AC5: stable session id and turn index -----------------------------------------------


async def test_turn_index_increments_per_send(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, success_turn(), success_turn(), sink=sink)
    await _send(agent, "one")
    await _send(agent, "two")
    assert [(r.session_id, r.turn) for r in sink.records] == [("sess-1", 0), ("sess-1", 1)]


async def test_skipped_turn_still_advances_the_index(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    failed = [result(None, is_error=True, subtype="error_during_execution")]
    agent, _ = _agent(monkeypatch, failed, success_turn(), sink=sink)
    await _send(agent)
    await _send(agent)
    assert [r.turn for r in sink.records] == [1]


async def test_agent_generates_a_stable_session_id(monkeypatch: pytest.MonkeyPatch) -> None:
    sink = RecordingSink()
    agent, _ = _agent(monkeypatch, success_turn(), success_turn(), sink=sink, session_id=None)
    await _send(agent)
    await _send(agent)
    assert agent.session_id
    assert {r.session_id for r in sink.records} == {agent.session_id}


async def test_generated_session_ids_differ(monkeypatch: pytest.MonkeyPatch) -> None:
    first, _ = _agent(monkeypatch, session_id=None)
    second, _ = _agent(monkeypatch, session_id=None)
    assert first.session_id != second.session_id


# ---- build_options() unchanged by the knowledge collaborator ----------------------------


def test_knowledge_sink_does_not_change_sdk_options(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(agent_module, "ClaudeSDKClient", lambda options: seen.append(options))
    config = AgentConfig()
    StreamingAgent(config, knowledge=RecordingSink(), session_id="s")
    expected = build_options(config)
    assert seen[0].model == expected.model
    assert seen[0].system_prompt == expected.system_prompt
    assert seen[0].allowed_tools == expected.allowed_tools
    assert seen[0].max_turns == expected.max_turns
    assert seen[0].include_partial_messages and seen[0].setting_sources == []


# ---- ITEM-8: database tool spans carry db.namespace --------------------------------------


async def test_send_records_database_namespace_on_tool_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", lambda name: provider.get_tracer(name))
    use = ToolUseBlock(id="k1", name="mcp__agent_tools__knowledge_query", input={"cypher": "x"})
    turn = [
        AssistantMessage(content=[use], model="claude-sonnet-5-5"),
        UserMessage(content=[ToolResultBlock(tool_use_id="k1", content='{"row_count": 0}')]),
        *success_turn(),
    ]
    client = FakeClient(turn)
    monkeypatch.setattr(agent_module, "ClaudeSDKClient", lambda options: client)
    config = AgentConfig(
        neo4j_uri="bolt://graph:7687", knowledge_tools_enabled=True, knowledge_database="kb"
    )
    await _send(StreamingAgent(config, session_id="s"))
    (span,) = [s for s in exporter.get_finished_spans() if s.name.startswith("execute_tool")]
    assert (span.attributes or {})["db.namespace"] == "kb"


async def test_knowledge_tool_error_does_not_fail_the_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    use = ToolUseBlock(id="k1", name="mcp__agent_tools__knowledge_schema", input={})
    error = '{"error": "knowledge database unavailable", "error_class": "ServiceUnavailable"}'
    turn = [
        AssistantMessage(content=[use], model="claude-sonnet-5-5"),
        UserMessage(content=[ToolResultBlock(tool_use_id="k1", content=error, is_error=True)]),
        *success_turn("The knowledge database is unavailable."),
    ]
    agent, _ = _agent(monkeypatch, turn)
    events = await _send(agent)
    final = events[-1]
    assert isinstance(final, TurnFinished)
    assert final.is_error is False
    assert final.result == "The knowledge database is unavailable."
