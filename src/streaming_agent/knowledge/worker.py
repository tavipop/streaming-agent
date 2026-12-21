"""Knowledge pipeline: extract every successful turn and store it in the background.

One `KnowledgeWorker` per process owns a bounded queue and a single consumer task, so upserts are
serialized. `submit()` never blocks or raises into the user's turn; failures are logged (class and
message only, never tracebacks or chained causes, which can carry conversation text) and traced.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import Link, Span, SpanContext, Status, StatusCode

from streaming_agent.config import AgentConfig
from streaming_agent.knowledge.extractor import Exchange, KnowledgeExtractor
from streaming_agent.knowledge.model import Extraction, VocabularyEntry
from streaming_agent.knowledge.store import (
    TurnSource,
    UpsertResult,
    knowledge_settings,
    shared_store,
)
from streaming_agent.observability.tracing import truncate

log = logging.getLogger(__name__)

SPAN_NAME = "knowledge.ingest"


@dataclass(frozen=True)
class TurnRecord:
    """One completed user/assistant turn, as submitted by the agent."""

    session_id: str
    turn: int
    user_text: str = field(repr=False)
    assistant_text: str = field(repr=False)
    ts: datetime
    trace_link: SpanContext | None = None  # the turn span, linked from the ingest span

    @property
    def is_empty(self) -> bool:
        return not (self.user_text.strip() or self.assistant_text.strip())


class TurnSink(Protocol):
    """Where the agent submits completed turns; `KnowledgeWorker` implements it."""

    def submit(self, record: TurnRecord) -> None: ...


class Extractor(Protocol):
    async def extract(
        self,
        exchange: Exchange,
        *,
        classes: Sequence[VocabularyEntry] = (),
        relation_types: Sequence[VocabularyEntry] = (),
        timeout_s: float | None = None,
    ) -> Extraction: ...


class Store(Protocol):
    async def vocabulary(
        self, limit: int
    ) -> tuple[list[VocabularyEntry], list[VocabularyEntry]]: ...

    async def upsert(self, extraction: Extraction, source: TurnSource) -> UpsertResult: ...

    async def close(self) -> None: ...


class KnowledgeWorker:
    """Bounded queue plus one consumer: vocabulary -> extract (with timeout) -> upsert."""

    def __init__(
        self,
        extractor: Extractor,
        store: Store,
        *,
        vocab_size: int,
        extract_timeout_s: float,
        queue_size: int,
        record_content: bool = False,
        tracer: trace.Tracer | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if queue_size < 1:
            raise ValueError(f"queue_size must be a positive integer, got {queue_size!r}")
        self._extractor = extractor
        self._store = store
        self._vocab_size = vocab_size
        self._extract_timeout_s = extract_timeout_s
        self._record_content = record_content
        self._tracer = tracer or trace.get_tracer(__name__)
        self._clock = clock
        self._queue: asyncio.Queue[TurnRecord] = asyncio.Queue(maxsize=queue_size)
        self._task: asyncio.Task[None] | None = None
        self._accepting = True
        self._busy = False
        self._dropped_since_span = 0
        self.dropped = 0

    def start(self) -> None:
        """Start the consumer task (needs a running event loop). Idempotent."""
        if self._task is None and self._accepting:
            self._task = asyncio.get_running_loop().create_task(self._run())

    def submit(self, record: TurnRecord) -> None:
        """Queue a record without blocking. Full queue: the oldest record is dropped."""
        if not self._accepting or record.is_empty:
            return
        if self._queue.full():
            self._queue.get_nowait()
            self._queue.task_done()
            self.dropped += 1
            self._dropped_since_span += 1
            log.warning(
                "knowledge queue full: dropped the oldest record (%d dropped in total)",
                self.dropped,
            )
        self._queue.put_nowait(record)

    async def stop(self, drain_timeout_s: float) -> None:
        """Stop accepting records, drain the queue for up to `drain_timeout_s`, close the store.

        An extraction still running at the timeout is cancelled, but its CLI process close always
        completes first (see `KnowledgeExtractor`), so this can overrun the timeout by the SDK's
        bounded close time.
        """
        self._accepting = False
        task, self._task = self._task, None
        try:
            if task is not None:
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(drain_timeout_s):
                        await self._queue.join()
            remaining = self._queue.qsize() + (1 if self._busy else 0)
            if remaining:
                self.dropped += remaining
                log.warning("knowledge worker stopped: dropped %d unprocessed record(s)", remaining)
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await self._close_store()

    async def _close_store(self) -> None:
        try:
            await self._store.close()
        except Exception as exc:
            log.warning("knowledge store close failed (%s: %s)", type(exc).__name__, exc)

    async def _run(self) -> None:
        while True:
            record = await self._queue.get()
            self._busy = True
            try:
                await self._process(record)
            except Exception as exc:  # e.g. tracing failed: keep consuming, log the class only
                log.warning("knowledge ingest crashed (%s)", type(exc).__name__)
            finally:
                self._busy = False
                self._queue.task_done()

    async def _process(self, record: TurnRecord) -> None:
        span = self._start_span(record)
        try:
            try:
                result = await self._ingest(record, span)
            except Exception as exc:
                span.set_attribute("error.type", type(exc).__name__)
                span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                log.warning("knowledge ingest failed (%s: %s)", type(exc).__name__, exc)
                return
            span.set_attributes(_result_attributes(result))
        except asyncio.CancelledError:
            span.set_status(Status(StatusCode.ERROR, "cancelled"))
            raise
        finally:
            span.end()

    async def _ingest(self, record: TurnRecord, span: Span) -> UpsertResult:
        classes, relation_types = await self._store.vocabulary(self._vocab_size)
        exchange = Exchange(user_text=record.user_text, assistant_text=record.assistant_text)
        start = self._clock()
        try:
            # The extractor applies the timeout itself, so it never cuts the SDK's process close.
            extraction = await self._extractor.extract(
                exchange,
                classes=classes,
                relation_types=relation_types,
                timeout_s=self._extract_timeout_s,
            )
        finally:
            span.set_attribute("knowledge.extract.duration_ms", _ms(self._clock() - start))
        source = TurnSource(session_id=record.session_id, turn=record.turn, ts=record.ts)
        start = self._clock()
        try:
            return await self._store.upsert(extraction, source)
        finally:
            span.set_attribute("knowledge.upsert.duration_ms", _ms(self._clock() - start))

    def _start_span(self, record: TurnRecord) -> Span:
        link = record.trace_link
        links = [Link(link)] if link is not None and link.is_valid else []
        dropped, self._dropped_since_span = self._dropped_since_span, 0
        attributes: dict[str, Any] = {
            "openinference.span.kind": "CHAIN",
            "session.id": record.session_id,
            "knowledge.turn": record.turn,
            "knowledge.queue.dropped": dropped,
        }
        if self._record_content:
            attributes["input.value"] = truncate(record.user_text)
            attributes["output.value"] = truncate(record.assistant_text)
        # A root span: ingestion runs after (and independently of) the user's turn.
        return self._tracer.start_span(
            SPAN_NAME, context=Context(), links=links, attributes=attributes
        )


def _ms(seconds: float) -> float:
    return round(seconds * 1000.0, 3)


def _result_attributes(result: UpsertResult) -> dict[str, int]:
    return {
        "knowledge.entities.created": result.entities_created,
        "knowledge.entities.reused": result.entities_reused,
        "knowledge.relations.created": result.relations_created,
        "knowledge.relations.updated": result.relations_updated,
        "knowledge.relations.skipped": result.relations_skipped,
        "knowledge.classes.created": result.classes_created,
        "knowledge.relation_types.created": result.relation_types_created,
    }


def build_worker(config: AgentConfig) -> KnowledgeWorker | None:
    """The process's worker, or None (nothing constructed) when the pipeline is off."""
    settings = knowledge_settings(config)
    if not config.knowledge_enabled or settings is None:
        return None
    return KnowledgeWorker(
        KnowledgeExtractor(config),
        shared_store(settings),
        vocab_size=config.knowledge_vocab_size,
        extract_timeout_s=config.knowledge_extract_timeout_s,
        queue_size=config.knowledge_queue_size,
        record_content=config.trace_content,
    )
