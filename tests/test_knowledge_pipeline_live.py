"""Live: a real agent turn reaches the real extractor via the worker. Run: uv run pytest -m live"""

import os
from collections.abc import Sequence

import pytest

from streaming_agent import AgentConfig, StreamingAgent
from streaming_agent.knowledge.extractor import Exchange, KnowledgeExtractor
from streaming_agent.knowledge.model import Extraction, VocabularyEntry
from streaming_agent.knowledge.store import TurnSource, UpsertResult
from streaming_agent.knowledge.worker import KnowledgeWorker

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set"),
]


class SpyExtractor:
    """Records the exchanges it receives and delegates to the real extractor."""

    def __init__(self, config: AgentConfig) -> None:
        self.real = KnowledgeExtractor(config)
        self.exchanges: list[Exchange] = []

    async def extract(
        self,
        exchange: Exchange,
        *,
        classes: Sequence[VocabularyEntry] = (),
        relation_types: Sequence[VocabularyEntry] = (),
        timeout_s: float | None = None,
    ) -> Extraction:
        self.exchanges.append(exchange)
        return await self.real.extract(
            exchange, classes=classes, relation_types=relation_types, timeout_s=timeout_s
        )


class FakeStore:
    def __init__(self) -> None:
        self.upserts: list[tuple[Extraction, TurnSource]] = []

    async def vocabulary(self, limit: int) -> tuple[list[VocabularyEntry], list[VocabularyEntry]]:
        return [], []

    async def upsert(self, extraction: Extraction, source: TurnSource) -> UpsertResult:
        self.upserts.append((extraction, source))
        return UpsertResult()

    async def close(self) -> None:
        return None


async def test_real_turn_reaches_extraction() -> None:
    config = AgentConfig.from_env()
    extractor, store = SpyExtractor(config), FakeStore()
    worker = KnowledgeWorker(extractor, store, vocab_size=10, extract_timeout_s=120.0, queue_size=5)
    worker.start()
    prompt = "Paris is the capital of France. Reply with one short sentence. Do not use tools."
    async with StreamingAgent(config, knowledge=worker, session_id="live-session") as agent:
        _ = [event async for event in agent.send(prompt)]
    await worker.stop(180.0)

    (exchange,) = extractor.exchanges
    assert exchange.user_text == prompt
    assert exchange.assistant_text.strip()
    (_, source) = store.upserts[0]
    assert (source.session_id, source.turn) == ("live-session", 0)
