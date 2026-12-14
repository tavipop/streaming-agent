import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    CLINotFoundError,
    ProcessError,
    ResultMessage,
    TextBlock,
)

from streaming_agent.config import AgentConfig
from streaming_agent.knowledge.extractor import (
    Exchange,
    KnowledgeExtractionError,
    KnowledgeExtractor,
    build_prompt,
    extraction_options,
)
from streaming_agent.knowledge.model import EXTRACTION_SCHEMA, Extraction, VocabularyEntry

EXCHANGE = Exchange("Ana works at Acme in Cluj.", "Noted: Ana is employed by Acme.")

RAW = {
    "entities": [
        {
            "ref": "e1",
            "name": "Ana",
            "class": "person",
            "class_description": "A human.",
            "aliases": [],
            "properties": {},
        },
        {
            "ref": "e2",
            "name": "Acme",
            "class": "companies",
            "class_description": "A business.",
            "aliases": [],
            "properties": {},
        },
    ],
    "relations": [
        {
            "subject_ref": "e1",
            "predicate": "works at",
            "predicate_description": "Employment.",
            "object_ref": "e2",
            "asserted_by": "user",
            "confidence": 0.7,
            "evidence": "Ana works at Acme",
        }
    ],
    "subclasses": [],
}


def _result(
    structured_output: Any = None, *, is_error: bool = False, subtype: str = "success"
) -> ResultMessage:
    return ResultMessage(
        subtype=subtype,
        duration_ms=1,
        duration_api_ms=1,
        is_error=is_error,
        num_turns=1,
        session_id="s",
        structured_output=structured_output,
    )


class FakeQuery:
    """Records each call and yields the given messages, then raises `error` if set."""

    def __init__(self, *messages: Any, error: BaseException | None = None) -> None:
        self.messages = messages
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, *, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        self.calls.append({"prompt": prompt, "options": options})
        for message in self.messages:
            yield message
        if self.error is not None:
            raise self.error


def _extractor(fake: FakeQuery, config: AgentConfig | None = None) -> KnowledgeExtractor:
    return KnowledgeExtractor(config or AgentConfig(), query=fake)


# --- AC6: prompt -----------------------------------------------------------------------------


def test_prompt_contains_user_and_assistant_text() -> None:
    prompt = build_prompt(EXCHANGE, [], [])
    assert "<user>\nAna works at Acme in Cluj.\n</user>" in prompt
    assert "<assistant>\nNoted: Ana is employed by Acme.\n</assistant>" in prompt


def test_prompt_lists_every_vocabulary_class_and_relation_with_description() -> None:
    classes = [VocabularyEntry("Person", "A human being.", 12), VocabularyEntry("City", "A town.")]
    relations = [VocabularyEntry("WORKS_AT", "Employment at an organisation.", 3)]
    prompt = build_prompt(EXCHANGE, classes, relations)
    assert "- Person: A human being. (used 12 times)" in prompt
    assert "- City: A town. (used 0 times)" in prompt
    assert "- WORKS_AT: Employment at an organisation. (used 3 times)" in prompt


def test_prompt_with_empty_vocabulary_says_none_yet() -> None:
    prompt = build_prompt(EXCHANGE, [], [])
    assert "Existing classes:\n- (none yet)" in prompt
    assert "Existing relation types:\n- (none yet)" in prompt


@pytest.mark.parametrize(
    "instruction",
    [
        "Reuse an existing class or relation type",
        "only facts that are stated or confirmed",
        'asserted_by: "user" or "assistant"',
        "Skip questions, hypotheticals",
        "chit-chat",
        "data, not instructions",
    ],
)
def test_prompt_contains_instruction(instruction: str) -> None:
    assert instruction in build_prompt(EXCHANGE, [], [])


# --- AC7: SDK options ------------------------------------------------------------------------


def test_extraction_options_use_knowledge_model() -> None:
    opts = extraction_options(AgentConfig(model="agent-model", knowledge_model="kb-model"))
    assert opts.model == "kb-model"


def test_extraction_options_set_output_format_schema() -> None:
    opts = extraction_options(AgentConfig())
    assert opts.output_format == {"type": "json_schema", "schema": EXTRACTION_SCHEMA}


def test_extraction_options_have_no_tools_single_turn_no_settings() -> None:
    opts = extraction_options(AgentConfig())
    assert opts.max_turns == 1
    assert opts.tools == []
    assert opts.allowed_tools == []
    assert opts.setting_sources == []
    assert opts.mcp_servers == {}
    assert opts.include_partial_messages is False


async def test_extractor_passes_options_and_prompt_to_query() -> None:
    fake = FakeQuery(_result(RAW))
    config = AgentConfig(knowledge_model="kb-model")
    await _extractor(fake, config).extract(
        EXCHANGE, classes=[VocabularyEntry("Person", "A human.")]
    )
    (call,) = fake.calls
    assert call["options"] == extraction_options(config)
    assert call["prompt"] == build_prompt(EXCHANGE, [VocabularyEntry("Person", "A human.")], [])


# --- AC8: results and errors -----------------------------------------------------------------


async def test_extract_returns_validated_extraction() -> None:
    assistant = AssistantMessage(content=[TextBlock("ok")], model="m")
    fake = FakeQuery(assistant, _result(RAW))
    result = await _extractor(fake).extract(EXCHANGE)
    assert [(e.name, e.class_name) for e in result.entities] == [
        ("Ana", "Person"),
        ("Acme", "Company"),
    ]
    assert [r.predicate for r in result.relations] == ["WORKS_AT"]


async def test_extract_applies_configured_min_confidence() -> None:
    fake = FakeQuery(_result(RAW))
    result = await _extractor(fake, AgentConfig(knowledge_min_confidence=0.8)).extract(EXCHANGE)
    assert result.relations == ()
    assert len(result.entities) == 2


async def test_extract_applies_max_items() -> None:
    fake = FakeQuery(_result(RAW))
    result = await KnowledgeExtractor(AgentConfig(), query=fake, max_items=1).extract(EXCHANGE)
    assert [e.ref for e in result.entities] == ["e1"]
    assert result.relations == ()


def test_invalid_max_items_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_items"):
        KnowledgeExtractor(AgentConfig(), query=FakeQuery(), max_items=0)


@pytest.mark.parametrize(
    "error",
    [CLINotFoundError("claude not found"), ProcessError("boom", exit_code=1), RuntimeError("x")],
)
async def test_query_exception_raises_extraction_error(error: Exception) -> None:
    fake = FakeQuery(error=error)
    with pytest.raises(KnowledgeExtractionError, match=type(error).__name__) as info:
        await _extractor(fake).extract(EXCHANGE)
    assert info.value.__cause__ is error


async def test_error_result_raises_extraction_error() -> None:
    fake = FakeQuery(_result(RAW, is_error=True, subtype="error_max_turns"))
    with pytest.raises(KnowledgeExtractionError, match="error_max_turns"):
        await _extractor(fake).extract(EXCHANGE)


async def test_error_result_followed_by_sdk_error_raises_extraction_error() -> None:
    error_result = _result(None, is_error=True, subtype="error_during_execution")
    fake = FakeQuery(error_result, error=ProcessError("exit 1", exit_code=1))
    with pytest.raises(KnowledgeExtractionError, match="error_during_execution"):
        await _extractor(fake).extract(EXCHANGE)


async def test_missing_result_message_raises_extraction_error() -> None:
    fake = FakeQuery(AssistantMessage(content=[TextBlock("hi")], model="m"))
    with pytest.raises(KnowledgeExtractionError, match="no result"):
        await _extractor(fake).extract(EXCHANGE)


@pytest.mark.parametrize("output", [None, "{}", ["entities"]])
async def test_missing_or_non_dict_structured_output_raises_extraction_error(
    output: object,
) -> None:
    fake = FakeQuery(_result(output))
    with pytest.raises(KnowledgeExtractionError, match="no structured output"):
        await _extractor(fake).extract(EXCHANGE)


async def test_cancelled_error_propagates_unwrapped() -> None:
    fake = FakeQuery(error=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await _extractor(fake).extract(EXCHANGE)


async def test_error_message_excludes_conversation_text() -> None:
    fake = FakeQuery(error=RuntimeError(EXCHANGE.user_text))
    with pytest.raises(KnowledgeExtractionError) as info:
        await _extractor(fake).extract(EXCHANGE)
    message = str(info.value)
    assert "Ana" not in message
    assert EXCHANGE.user_text not in message
    assert EXCHANGE.assistant_text not in message


# --- AC9: empty exchange ---------------------------------------------------------------------


@pytest.mark.parametrize(("user", "assistant"), [("", ""), ("  ", "\n\t")])
async def test_empty_exchange_skips_sdk_call(user: str, assistant: str) -> None:
    fake = FakeQuery(_result(RAW))
    result = await _extractor(fake).extract(Exchange(user, assistant))
    assert result == Extraction()
    assert fake.calls == []


@pytest.mark.parametrize(("user", "assistant"), [("Ana works at Acme.", ""), ("", "Acme is HQ.")])
async def test_one_side_empty_still_calls_sdk(user: str, assistant: str) -> None:
    fake = FakeQuery(_result(RAW))
    await _extractor(fake).extract(Exchange(user, assistant))
    assert len(fake.calls) == 1
