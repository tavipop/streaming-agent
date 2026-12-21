"""Knowledge extractor against the real API. Run with:  uv run pytest -m live"""

import os

import pytest

from streaming_agent import AgentConfig
from streaming_agent.knowledge.extractor import Exchange, KnowledgeExtractor

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set"),
]


async def test_extracts_entity_and_relation_from_factual_exchange() -> None:
    extractor = KnowledgeExtractor(AgentConfig.from_env())
    exchange = Exchange("Ana works at Acme in Cluj.", "Got it: Ana works at Acme, in Cluj.")

    result = await extractor.extract(exchange)

    assert result.entities, "expected at least one entity"
    assert result.relations, "expected at least one relation"
