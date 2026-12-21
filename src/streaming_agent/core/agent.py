"""The agent: a thin wrapper around ClaudeSDKClient with streaming turned on."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from types import TracebackType
from typing import Any

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
from opentelemetry import trace

from streaming_agent.config import AgentConfig
from streaming_agent.events import (
    AgentEvent,
    LlmError,
    TextDelta,
    TurnFinished,
    final_text,
    to_agent_events,
)
from streaming_agent.integrations import graph
from streaming_agent.knowledge import reader as knowledge_reader
from streaming_agent.knowledge.worker import TurnRecord, TurnSink
from streaming_agent.observability.tracing import TurnTracer
from streaming_agent.tools import registry as tools


def build_options(config: AgentConfig) -> ClaudeAgentOptions:
    enabled = tools.enabled_tools(config)
    system_prompt = config.system_prompt
    if config.graph_enabled:
        system_prompt += "\n\n" + graph.prompt_guidance(config.graph_max_rows)
    if config.knowledge_tools_active:
        system_prompt += "\n\n" + knowledge_reader.prompt_guidance(config.graph_max_rows)
    return ClaudeAgentOptions(
        model=config.model,
        system_prompt=system_prompt,
        max_turns=config.max_turns,
        permission_mode=config.permission_mode,
        mcp_servers={tools.SERVER_NAME: tools.build_server(enabled)},
        allowed_tools=[*config.allowed_tools, *tools.allowed_tool_names(enabled)],
        include_partial_messages=True,  # <- token-level streaming
        setting_sources=[],  # don't inherit this repo's .claude/ settings at runtime
    )


class StreamingAgent:
    """Multi-turn agent session. Use as an async context manager.

    async with StreamingAgent(config) as agent:
        async for event in agent.send("hello"):
            ...
    """

    def __init__(
        self,
        config: AgentConfig | None = None,
        *,
        knowledge: TurnSink | None = None,
        session_id: str | None = None,
    ) -> None:
        self.config = config or AgentConfig.from_env()
        # Stable per conversation: provenance for the knowledge pipeline (REST passes its own id).
        self.session_id = session_id or uuid.uuid4().hex
        self._knowledge = knowledge
        self._turns = 0  # 0-based index of the next turn; every send() counts
        self._interrupted = False
        self._db_namespaces = tools.tool_databases(self.config)
        self._client = ClaudeSDKClient(options=build_options(self.config))

    async def __aenter__(self) -> StreamingAgent:
        await self._client.connect()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._client.disconnect()

    async def send(self, prompt: str) -> AsyncIterator[AgentEvent]:
        """Send one user message and stream back events until the turn finishes."""
        turn = TurnTracer(
            trace.get_tracer(__name__),
            model=self.config.model,
            record_content=self.config.trace_content,
            max_turns=self.config.max_turns,
            db_namespaces=self._db_namespaces,
        )
        turn_index, self._turns = self._turns, self._turns + 1
        self._interrupted = False
        outcome = _TurnOutcome()
        turn.start(prompt)
        try:
            await self._client.query(prompt)
            messages: AsyncIterator[Any] = self._client.receive_response()
            async for event in to_agent_events(turn.wrap(messages)):
                outcome.add(event)
                yield event
        except BaseException as exc:
            turn.finish(exc)
            raise
        else:
            turn.finish()
            if self._knowledge is None or self._interrupted:
                return
            text = outcome.recordable_text()
            if text is not None:
                link = turn.span_context
                self._knowledge.submit(
                    TurnRecord(
                        session_id=self.session_id,
                        turn=turn_index,
                        user_text=prompt,
                        assistant_text=text,
                        ts=datetime.now(UTC),
                        trace_link=link if link.is_valid else None,
                    )
                )

    async def interrupt(self) -> None:
        self._interrupted = True
        await self._client.interrupt()


class _TurnOutcome:
    """What the knowledge pipeline needs from a turn's events."""

    def __init__(self) -> None:
        self.deltas: list[str] = []
        self.llm_error = False
        self.finished: TurnFinished | None = None

    def add(self, event: AgentEvent) -> None:
        if isinstance(event, TextDelta):
            self.deltas.append(event.text)
        elif isinstance(event, LlmError):
            self.llm_error = True
        elif isinstance(event, TurnFinished):
            self.finished = event

    def recordable_text(self) -> str | None:
        """The assistant's answer when the turn succeeded, else None (nothing to record)."""
        done = self.finished
        if done is None or self.llm_error or done.interrupted:
            return None
        text = final_text(done, self.deltas)
        if done.max_turns_reached:
            # Graceful stop, as in REST: what was produced before the cap, if anything.
            text = text or "".join(self.deltas)
            return text if text.strip() else None
        return None if done.is_error else text
