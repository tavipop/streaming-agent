import asyncio
import logging
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanContext, StatusCode, TraceFlags

from query_fakes import SlowCloseQuery, StalledQuery, ok_result
from streaming_agent.config import AgentConfig
from streaming_agent.knowledge import worker as worker_module
from streaming_agent.knowledge.extractor import Exchange, KnowledgeExtractor
from streaming_agent.knowledge.model import ExtractedEntity, Extraction, VocabularyEntry
from streaming_agent.knowledge.store import KnowledgeStore, TurnSource, UpsertResult
from streaming_agent.knowledge.worker import KnowledgeWorker, TurnRecord, build_worker

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
CLASSES = [VocabularyEntry("City", "A city.", 3)]
RELATION_TYPES = [VocabularyEntry("CAPITAL_OF", "Is the capital of.", 2)]
EXTRACTION = Extraction(
    entities=(ExtractedEntity(ref="e1", name="Paris", norm_name="paris", class_name="City"),)
)
UPSERTED = UpsertResult(
    entities_created=2,
    entities_reused=1,
    relations_created=3,
    relations_updated=4,
    relations_skipped=5,
    classes_created=6,
    relation_types_created=7,
)
LINK = SpanContext(trace_id=0xABC, span_id=0xDEF, is_remote=False, trace_flags=TraceFlags(1))


def _record(turn: int = 0, user: str = "Where is Paris?", answer: str = "In France.") -> TurnRecord:
    return TurnRecord(session_id="sess-1", turn=turn, user_text=user, assistant_text=answer, ts=T0)


class FakeExtractor:
    def __init__(
        self,
        calls: list[Any],
        *,
        error: Exception | None = None,
        gate: asyncio.Event | None = None,
    ) -> None:
        self.calls = calls
        self.error = error
        self.gate = gate
        self.active = 0
        self.max_active = 0
        self.timeouts: list[float | None] = []

    async def extract(
        self,
        exchange: Exchange,
        *,
        classes: Sequence[VocabularyEntry] = (),
        relation_types: Sequence[VocabularyEntry] = (),
        timeout_s: float | None = None,
    ) -> Extraction:
        self.calls.append(("extract", exchange, list(classes), list(relation_types)))
        self.timeouts.append(timeout_s)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.gate is not None:
                await self.gate.wait()
            if self.error is not None:
                error, self.error = self.error, None  # fail once, then succeed
                raise error
            return EXTRACTION
        finally:
            self.active -= 1


class FakeStore:
    def __init__(
        self,
        calls: list[Any],
        *,
        vocabulary_error: Exception | None = None,
        upsert_error: Exception | None = None,
        close_error: Exception | None = None,
    ) -> None:
        self.calls = calls
        self.vocabulary_error = vocabulary_error
        self.upsert_error = upsert_error
        self.close_error = close_error
        self.closed = False

    async def vocabulary(self, limit: int) -> tuple[list[VocabularyEntry], list[VocabularyEntry]]:
        self.calls.append(("vocabulary", limit))
        if self.vocabulary_error is not None:
            error, self.vocabulary_error = self.vocabulary_error, None
            raise error
        return CLASSES, RELATION_TYPES

    async def upsert(self, extraction: Extraction, source: TurnSource) -> UpsertResult:
        self.calls.append(("upsert", extraction, source))
        if self.upsert_error is not None:
            error, self.upsert_error = self.upsert_error, None
            raise error
        return UPSERTED

    async def close(self) -> None:
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


class Harness:
    def __init__(
        self,
        *,
        extractor: dict[str, Any] | None = None,
        store: dict[str, Any] | None = None,
        content: bool = False,
        queue_size: int = 10,
        extract_timeout_s: float = 60.0,
        ticks: Iterator[float] | None = None,
        query: Any = None,
        tracer: Any = None,
    ) -> None:
        self.calls: list[Any] = []
        self.extractor = FakeExtractor(self.calls, **(extractor or {}))
        self.store = FakeStore(self.calls, **(store or {}))
        self.exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        clock = ticks if ticks is not None else iter(float(i) for i in range(1_000))
        real = KnowledgeExtractor(AgentConfig(), query=query) if query is not None else None
        self.worker = KnowledgeWorker(
            real or self.extractor,
            self.store,
            vocab_size=7,
            extract_timeout_s=extract_timeout_s,
            queue_size=queue_size,
            record_content=content,
            tracer=tracer or provider.get_tracer("test"),
            clock=lambda: next(clock),
        )

    def spans(self) -> list[ReadableSpan]:
        return list(self.exporter.get_finished_spans())

    async def run(self, *records: TurnRecord) -> None:
        """Start, submit and drain: processing completes without real sleeps."""
        self.worker.start()
        for record in records:
            self.worker.submit(record)
        await self.worker.stop(10.0)

    def upserted_turns(self) -> list[int]:
        return [c[2].turn for c in self.calls if c[0] == "upsert"]


# ---- AC6: order of calls ---------------------------------------------------------------


async def test_worker_calls_vocabulary_extract_upsert_in_order() -> None:
    h = Harness()
    await h.run(_record(turn=4))
    assert [c[0] for c in h.calls] == ["vocabulary", "extract", "upsert"]
    assert h.calls[0] == ("vocabulary", 7)
    _, exchange, classes, relation_types = h.calls[1]
    assert exchange == Exchange(user_text="Where is Paris?", assistant_text="In France.")
    assert (classes, relation_types) == (CLASSES, RELATION_TYPES)
    assert h.calls[2] == ("upsert", EXTRACTION, TurnSource(session_id="sess-1", turn=4, ts=T0))


# ---- AC7: one at a time, in order ------------------------------------------------------


async def test_records_processed_sequentially_in_submission_order() -> None:
    gate = asyncio.Event()
    gate.set()
    h = Harness(extractor={"gate": gate})
    await h.run(_record(0), _record(1), _record(2))
    assert h.upserted_turns() == [0, 1, 2]
    assert h.extractor.max_active == 1


# ---- AC8: bounded queue ------------------------------------------------------------------


async def test_full_queue_drops_oldest_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    h = Harness(queue_size=2)
    with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
        for turn in range(3):  # not started yet, so the queue fills deterministically
            h.worker.submit(_record(turn))
    assert h.worker.dropped == 1
    assert "dropped the oldest record" in caplog.text
    await h.run()
    assert h.upserted_turns() == [1, 2]


async def test_queue_drops_are_recorded_on_next_span() -> None:
    h = Harness(queue_size=1)
    h.worker.submit(_record(0))
    h.worker.submit(_record(1))
    await h.run()
    (span,) = h.spans()
    assert span.attributes is not None
    assert span.attributes["knowledge.queue.dropped"] == 1


def test_submit_returns_without_a_running_worker() -> None:
    h = Harness(queue_size=1)
    h.worker.submit(_record(0))
    h.worker.submit(_record(1))  # full: no block, no raise
    assert h.worker.dropped == 1


def test_queue_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match="queue_size"):
        KnowledgeWorker(
            FakeExtractor([]), FakeStore([]), vocab_size=1, extract_timeout_s=1, queue_size=0
        )


# ---- AC9: failures are isolated ----------------------------------------------------------


def _chained(message: str) -> RuntimeError:
    error = RuntimeError(message)
    error.__cause__ = ValueError("SECRET conversation text")
    return error


@pytest.mark.parametrize(
    ("harness_kw", "error_type"),
    [
        ({"extractor": {"error": _chained("extract boom")}}, "RuntimeError"),
        ({"store": {"vocabulary_error": _chained("vocab boom")}}, "RuntimeError"),
        ({"store": {"upsert_error": _chained("upsert boom")}}, "RuntimeError"),
    ],
    ids=["extractor-raises", "vocabulary-raises", "upsert-raises"],
)
async def test_failure_is_logged_traced_and_worker_continues(
    caplog: pytest.LogCaptureFixture, harness_kw: dict[str, Any], error_type: str
) -> None:
    h = Harness(**harness_kw)
    with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
        await h.run(_record(0), _record(1))
    assert h.upserted_turns()[-1] == 1  # the next record is still processed
    failed, ok = h.spans()
    assert failed.status.status_code is StatusCode.ERROR
    assert failed.attributes is not None and failed.attributes["error.type"] == error_type
    assert not failed.events  # no record_exception, so no stacktrace in the span
    assert ok.status.status_code is not StatusCode.ERROR
    (log_record,) = [r for r in caplog.records if "ingest failed" in r.getMessage()]
    assert "(RuntimeError: " in log_record.getMessage()
    assert log_record.exc_info is None
    assert "SECRET" not in caplog.text


async def test_extractor_receives_configured_timeout() -> None:
    h = Harness(extract_timeout_s=12.5)
    await h.run(_record(0))
    assert h.extractor.timeouts == [12.5]


async def test_extraction_timeout_closes_query_and_is_logged_and_traced(
    caplog: pytest.LogCaptureFixture,
) -> None:
    query = StalledQuery()
    h = Harness(query=query, extract_timeout_s=0)
    with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
        await h.run(_record(0))
    assert query.started.is_set() and query.closed
    assert "(TimeoutError: extraction call timed out after 0s)" in caplog.text
    assert h.upserted_turns() == []
    (span,) = h.spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes is not None and span.attributes["error.type"] == "TimeoutError"


async def test_drain_timeout_waits_for_extraction_close() -> None:
    query = SlowCloseQuery(ok_result())
    h = Harness(query=query)
    h.worker.start()
    h.worker.submit(_record(0))
    stopping = asyncio.create_task(h.worker.stop(0))
    await query.closing.wait()  # the CLI process is being closed when the drain times out
    for _ in range(3):
        await asyncio.sleep(0)
    assert not stopping.done()  # stop() does not cut the close short
    query.release.set()
    await stopping
    assert query.closed
    assert h.worker.dropped == 1  # the in-flight record was not stored
    assert h.upserted_turns() == []
    assert h.store.closed


class FailOnceTracer:
    """Delegates to a real tracer, but the first start_span raises (tracing backend failure)."""

    def __init__(self, tracer: Any) -> None:
        self.tracer = tracer
        self.failed = False

    def start_span(self, *args: Any, **kwargs: Any) -> Any:
        if not self.failed:
            self.failed = True
            raise RuntimeError("SECRET exporter failure")
        return self.tracer.start_span(*args, **kwargs)


async def test_consumer_survives_unexpected_failure(caplog: pytest.LogCaptureFixture) -> None:
    provider = TracerProvider()
    h = Harness(tracer=FailOnceTracer(provider.get_tracer("t")))
    with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
        await h.run(_record(0), _record(1))
    assert h.upserted_turns() == [1]
    assert h.worker.dropped == 0
    assert "knowledge ingest crashed (RuntimeError)" in caplog.text
    assert "SECRET" not in caplog.text


async def test_invalid_record_does_not_stop_the_worker() -> None:
    h = Harness()
    bad = TurnRecord(session_id=" ", turn=0, user_text="hi", assistant_text="hello", ts=T0)
    await h.run(bad, _record(1))
    assert h.upserted_turns() == [1]


# ---- AC10: empty records -----------------------------------------------------------------


async def test_empty_record_is_skipped() -> None:
    h = Harness()
    await h.run(_record(user=" ", answer="\n"))
    assert h.calls == []
    assert h.spans() == []


# ---- AC11: lifecycle ---------------------------------------------------------------------


async def test_stop_drains_queue_and_closes_store() -> None:
    h = Harness()
    await h.run(_record(0), _record(1))
    assert h.upserted_turns() == [0, 1]
    assert h.worker.dropped == 0
    assert h.store.closed


async def test_stop_timeout_drops_remaining_and_logs_count(
    caplog: pytest.LogCaptureFixture,
) -> None:
    h = Harness(extractor={"gate": asyncio.Event()})  # extraction never finishes
    h.worker.start()
    for turn in range(3):
        h.worker.submit(_record(turn))
    with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
        await h.worker.stop(0)
    assert h.worker.dropped == 3  # one in flight + two queued
    assert "dropped 3 unprocessed record(s)" in caplog.text
    assert h.store.closed
    (span,) = h.spans()  # the in-flight record's span is ended as cancelled
    assert span.status.status_code is StatusCode.ERROR


async def test_stop_without_start_counts_queued_records() -> None:
    h = Harness()
    h.worker.submit(_record(0))
    await h.worker.stop(10.0)
    assert h.worker.dropped == 1
    assert h.calls == []
    assert h.store.closed


async def test_submit_after_stop_is_noop() -> None:
    h = Harness()
    await h.run()
    h.worker.submit(_record(0))
    h.worker.start()  # can't restart a stopped worker
    await h.worker.stop(10.0)
    assert h.calls == []
    assert h.worker.dropped == 0


async def test_store_close_failure_is_logged_not_raised(caplog: pytest.LogCaptureFixture) -> None:
    h = Harness(store={"close_error": RuntimeError("close boom")})
    with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
        await h.run()
    assert "knowledge store close failed (RuntimeError: close boom)" in caplog.text


# ---- AC12: tracing -----------------------------------------------------------------------


async def test_ingest_span_is_root_with_counts_and_durations() -> None:
    h = Harness(ticks=iter([10.0, 10.5, 11.0, 11.25]))
    await h.run(_record(turn=2))
    (span,) = h.spans()
    assert span.name == "knowledge.ingest"
    assert span.parent is None
    assert span.status.status_code is not StatusCode.ERROR
    assert span.attributes is not None
    assert dict(span.attributes) == {
        "openinference.span.kind": "CHAIN",
        "session.id": "sess-1",
        "knowledge.turn": 2,
        "knowledge.queue.dropped": 0,
        "knowledge.extract.duration_ms": 500.0,
        "knowledge.upsert.duration_ms": 250.0,
        "knowledge.entities.created": 2,
        "knowledge.entities.reused": 1,
        "knowledge.relations.created": 3,
        "knowledge.relations.updated": 4,
        "knowledge.relations.skipped": 5,
        "knowledge.classes.created": 6,
        "knowledge.relation_types.created": 7,
    }


async def test_ingest_span_links_turn_span() -> None:
    h = Harness()
    record = TurnRecord(
        session_id="sess-1", turn=0, user_text="q", assistant_text="a", ts=T0, trace_link=LINK
    )
    await h.run(record)
    (span,) = h.spans()
    assert [link.context for link in span.links] == [LINK]


async def test_ingest_span_has_no_content_by_default() -> None:
    h = Harness()
    await h.run(_record())
    (span,) = h.spans()
    assert span.attributes is not None
    assert "input.value" not in span.attributes
    assert "output.value" not in span.attributes
    assert not any("Paris" in str(v) for v in span.attributes.values())


async def test_ingest_span_records_truncated_content_when_enabled() -> None:
    h = Harness(content=True)
    await h.run(_record(answer="x" * 5000))
    (span,) = h.spans()
    assert span.attributes is not None
    assert span.attributes["input.value"] == "Where is Paris?"
    output = str(span.attributes["output.value"])
    assert output.startswith("x" * 4000) and "truncated 1000" in output


def test_turn_record_repr_hides_text() -> None:
    assert "Paris" not in repr(_record())


# ---- AC1: build_worker -------------------------------------------------------------------


def test_build_worker_returns_none_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("must not be constructed")

    monkeypatch.setattr(worker_module, "KnowledgeExtractor", fail)
    monkeypatch.setattr(worker_module, "shared_store", fail)
    assert build_worker(AgentConfig(neo4j_uri="bolt://graph:7687")) is None
    assert build_worker(AgentConfig(knowledge_enabled=True)) is None  # no NEO4J_URI


def test_build_worker_when_enabled_does_not_connect() -> None:
    config = AgentConfig(knowledge_enabled=True, neo4j_uri="bolt://graph:7687")
    worker = build_worker(config)
    assert isinstance(worker, KnowledgeWorker)
    assert isinstance(worker._extractor, KnowledgeExtractor)
    assert isinstance(worker._store, KnowledgeStore)
    assert worker._store._driver is None  # lazy: nothing connects until the first record
