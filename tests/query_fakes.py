"""Fake SDK `query()` streams for the extractor's timeout / close behaviour (no CLI, no sleeps)."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from claude_agent_sdk import ClaudeAgentOptions, ResultMessage

RAW = {
    "entities": [{"ref": "e1", "name": "Paris", "class": "City"}],
    "relations": [],
    "subclasses": [],
}


def ok_result() -> ResultMessage:
    return ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="s",
        structured_output=RAW,
    )


class StalledQuery:
    """Yields `messages`, then waits for a message that never comes. Records its close."""

    def __init__(self, *messages: Any) -> None:
        self.messages = messages
        self.started = asyncio.Event()
        self.closed = False

    async def __call__(self, *, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        try:
            for message in self.messages:
                yield message
            self.started.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)  # an await in close must not be re-cancelled
            self.closed = True


class SlowCloseQuery:
    """Yields `messages`; its close (the SDK's process shutdown) waits until `release` is set."""

    def __init__(self, *messages: Any) -> None:
        self.messages = messages
        self.closing = asyncio.Event()
        self.release = asyncio.Event()
        self.after_result_read = False
        self.closed = False

    async def __call__(self, *, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        try:
            for message in self.messages:
                yield message
            self.after_result_read = True  # only reached if the reader keeps reading
        finally:
            self.closing.set()
            await self.release.wait()
            self.closed = True


class FailingCloseQuery:
    """Waits for a message that never comes; its close raises an error carrying content."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def __call__(self, *, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        try:
            self.started.set()
            await asyncio.Event().wait()
            yield None  # never reached; makes this an async generator
        finally:
            raise RuntimeError("close failed: SECRET-CONTENT")
