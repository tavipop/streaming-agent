"""Fake Neo4j driver for the knowledge-store tests: records Cypher and parameters, no network."""

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from neo4j import Query

from streaming_agent.knowledge.store import KnowledgeSettings, KnowledgeStore, TurnSource

SETTINGS = KnowledgeSettings(
    uri="bolt://graph:7687",
    username="writer",
    password="s3cret",
    database="knowledge",
    timeout_s=7.5,
)
T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
SOURCE = TurnSource(session_id="sess-1", turn=3, ts=T0)

Responder = list[dict[str, Any]] | Exception | Callable[[dict[str, Any]], list[dict[str, Any]]]


@dataclass
class Call:
    query: str
    params: dict[str, Any]
    database: str | None
    access_mode: str | None
    tx: int | None  # transaction number, None for auto-commit statements
    timeout: float | None


@dataclass
class Transaction:
    kind: str
    timeout: float | None
    committed: bool = False
    rolled_back: bool = False


class FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def data(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def consume(self) -> None:
        return None


class FakeTx:
    def __init__(self, session: "FakeSession", number: int, timeout: float | None) -> None:
        self._session = session
        self._number = number
        self._timeout = timeout

    def run(self, query: str, parameters: dict[str, Any] | None = None) -> FakeResult:
        return self._session.driver.execute(
            query, parameters, self._session, self._number, self._timeout
        )


class FakeSession:
    def __init__(self, driver: "FakeDriver", config: dict[str, Any]) -> None:
        self.driver = driver
        self.database = config.get("database")
        self.access_mode = config.get("default_access_mode")

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def run(self, query: Query | str, parameters: dict[str, Any] | None = None) -> FakeResult:
        text = query.text if isinstance(query, Query) else query
        timeout = query.timeout if isinstance(query, Query) else None
        return self.driver.execute(text, parameters, self, None, timeout)

    def execute_write(self, work: Callable[..., Any], *args: Any) -> Any:
        return self._transaction("write", work, args)

    def execute_read(self, work: Callable[..., Any], *args: Any) -> Any:
        return self._transaction("read", work, args)

    def _transaction(self, kind: str, work: Callable[..., Any], args: tuple[Any, ...]) -> Any:
        record = Transaction(kind=kind, timeout=getattr(work, "timeout", None))
        self.driver.transactions.append(record)
        tx = FakeTx(self, len(self.driver.transactions), record.timeout)
        try:
            result = work(tx, *args)
        except BaseException:
            record.rolled_back = True
            raise
        record.committed = True
        return result


@dataclass
class FakeDriver:
    """Answers each statement from the first response whose marker occurs in the query."""

    responses: list[tuple[str, Responder]] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    transactions: list[Transaction] = field(default_factory=list)
    closed: bool = False

    def respond(self, marker: str, response: Responder) -> "FakeDriver":
        self.responses.append((marker, response))
        return self

    def session(self, **config: Any) -> FakeSession:
        return FakeSession(self, config)

    def close(self) -> None:
        self.closed = True

    def execute(
        self,
        query: str,
        parameters: dict[str, Any] | None,
        session: FakeSession,
        tx: int | None,
        timeout: float | None,
    ) -> FakeResult:
        params = dict(parameters or {})
        self.calls.append(Call(query, params, session.database, session.access_mode, tx, timeout))
        for marker, response in self.responses:
            if marker in query:
                if isinstance(response, Exception):
                    raise response
                return FakeResult(response(params) if callable(response) else response)
        return FakeResult([])

    def queries(self, marker: str) -> list[Call]:
        return [call for call in self.calls if marker in call.query]


class Connector:
    """Counts connects; fails the first `failures` attempts with `error`."""

    def __init__(
        self, driver: FakeDriver, failures: int = 0, error: Exception | None = None
    ) -> None:
        self.driver = driver
        self.failures = failures
        self.error = error or OSError("connection refused: bolt://writer:s3cret@graph:7687")
        self.calls = 0

    def __call__(self, settings: KnowledgeSettings) -> FakeDriver:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return self.driver


def fake_store(driver: FakeDriver, connector: Connector | None = None) -> KnowledgeStore:
    """Store with a fake driver, a clock that advances one minute per reading and ids e1, e2, ..."""
    minutes = itertools.count()
    ids = itertools.count(1)
    return KnowledgeStore(
        SETTINGS,
        connect=connector or Connector(driver),
        clock=lambda: T0 + timedelta(minutes=next(minutes)),
        new_id=lambda: f"id-{next(ids)}",
    )
