"""Fakes for StreamingAgent tests: a scripted ClaudeSDKClient, SDK messages and a recording sink."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from claude_agent_sdk import AssistantMessage, ResultMessage, StreamEvent, TextBlock

from streaming_agent.knowledge.worker import TurnRecord

MODEL = "claude-sonnet-5-5"


def delta(text: str) -> StreamEvent:
    event = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}
    return StreamEvent(uuid="u", session_id="sdk", event=event)


def assistant(text: str, error: Any = None) -> AssistantMessage:
    return AssistantMessage(content=[TextBlock(text)], model=MODEL, error=error)


def result(text: str | None = "Paris is the capital of France.", **kw: Any) -> ResultMessage:
    args: dict[str, Any] = {
        "subtype": "success",
        "duration_ms": 1,
        "duration_api_ms": 1,
        "is_error": False,
        "num_turns": 1,
        "session_id": "sdk",
        "result": text,
    }
    return ResultMessage(**(args | kw))


def success_turn(text: str = "Paris is the capital of France.") -> list[Any]:
    """A normal turn: text streamed as deltas AND repeated in the full AssistantMessage."""
    return [delta("Paris is "), delta("the capital of France."), assistant(text), result(text)]


class FakeClient:
    """Scripted ClaudeSDKClient: each query() plays the next script; exceptions are raised."""

    def __init__(self, *turns: list[Any]) -> None:
        self.turns = list(turns)
        self.prompts: list[str] = []
        self.interrupted = False
        self.block = asyncio.Event()  # awaited by a script item `BLOCK` (never set by default)

    async def connect(self) -> None:
        return None

    async def disconnect(self) -> None:
        return None

    async def query(self, prompt: str) -> None:
        self.prompts.append(prompt)

    async def receive_response(self) -> AsyncIterator[Any]:
        for item in self.turns.pop(0):
            if item is BLOCK:
                await self.block.wait()
            elif isinstance(item, BaseException):
                raise item
            else:
                yield item

    async def interrupt(self) -> None:
        self.interrupted = True


BLOCK = object()


class RecordingSink:
    def __init__(self) -> None:
        self.records: list[TurnRecord] = []

    def submit(self, record: TurnRecord) -> None:
        self.records.append(record)
