# ITEM-5: Build domain ontology — model and extractor

## Original request

> Having the AI Agent which users can conversate with, implemented with claude-agent-sdk. I want to build based on
> user-assistant conversation a Graph Knowledge as an ontology the concepts and properties/relationships. I want to use
> this ontology to formalize the knowledge, instead of using prose.

This item is the first of five (ITEM-5 … ITEM-9) from the approved design
(`~/.claude/plans/having-the-ai-agent-temporal-pawnda.md`). It delivers design steps 2–3 only: the pure ontology model
and the LLM extractor. Storage, background wiring, agent read tools and consolidation follow in ITEM-6 … ITEM-9.

## Story

As the operator of the agent, I want each user↔assistant exchange to be turned into a validated, structured extraction
of concepts (classes), entities, properties and typed relationships, so that the knowledge learned in conversations can
later be stored as a formal graph ontology instead of prose.

## Design decisions (agreed with the user)

- **Scope:** one shared domain knowledge base across all conversations; every fact keeps provenance
  (session, turn, who asserted it).
- **Extraction:** a background, structured-output Claude call per turn (separate from the conversational agent).
  This deliberately departs from ITEM-2's "no second LLM" decision.
- **Schema:** fully emergent. The LLM may create new classes and relation types. Drift is controlled by
  normalization, by giving the extractor the existing vocabulary to reuse, and later by a consolidation job (ITEM-9).
- **Storage (later items):** Neo4j, separate `knowledge` database.

## Proposed scope

- New pure module `src/streaming_agent/knowledge/model.py` (no I/O, no SDK types):
  - Dataclasses `ExtractedEntity`, `ExtractedRelation`, `ExtractedSubclass`, `Extraction`, and `VocabularyEntry`
    (name, description, usage count) for the vocabulary snapshot.
  - `EXTRACTION_SCHEMA`: the JSON schema passed as `output_format`:
    `entities[{ref, name, class, class_description, aliases[], properties{}}]`,
    `relations[{subject_ref, predicate, predicate_description, object_ref, asserted_by: user|assistant,
    confidence 0–1, evidence}]`, `subclasses[{sub, super}]`.
  - Normalizers: class names → `UpperCamelCase` singular; relation types → `UPPER_SNAKE`, matching
    `^[A-Z][A-Z0-9_]{1,40}$`; property keys → `snake_case`; entity `norm_name` (casefold, strip punctuation and
    leading articles).
  - `validate_extraction(raw, *, min_confidence, max_items)` → `Extraction`.
- New module `src/streaming_agent/knowledge/extractor.py`:
  - Builds the extraction prompt from one turn (user text, assistant text) and a vocabulary snapshot
    (`list[VocabularyEntry]` for classes and for relation types, passed in by the caller; ITEM-6 reads it from Neo4j).
  - Calls `claude_agent_sdk.query()` with `ClaudeAgentOptions(model=…, output_format={"type": "json_schema",
    "schema": EXTRACTION_SCHEMA}, max_turns=1, no tools, setting_sources=[])` and validates the structured output.
  - The `query` callable is injected so unit tests use fakes.
- Settings in `AgentConfig`: `AGENT_KNOWLEDGE_MODEL` (default `claude-haiku-5-5`),
  `AGENT_KNOWLEDGE_MIN_CONFIDENCE` (default `0.6`, float in [0, 1]).
- Not wired into `StreamingAgent`, the CLI or the REST API yet.

## Acceptance criteria

- **AC1:** Given a raw extraction dict that matches `EXTRACTION_SCHEMA`, when `validate_extraction` runs, then it
  returns an `Extraction` with normalized class names, relation types, property keys and entity `norm_name`s.
- **AC2:** Given class names like `"laptops"`, `"retail store"` and relation predicates like `"works at"`,
  `"employedBy"`, when normalized, then they become `Laptop`, `RetailStore`, `WORKS_AT`, `EMPLOYED_BY`. A predicate
  that can't be normalized to `^[A-Z][A-Z0-9_]{1,40}$` is dropped.
- **AC3:** Given relations that reference unknown entity refs, are self-loops, have `confidence` below
  `min_confidence`, or have `asserted_by` outside `user|assistant`, when validated, then those relations are dropped
  and the valid ones are kept. Malformed entities are dropped too, along with the relations that reference them.
- **AC4:** Given more entities or relations than `max_items`, when validated, then each list is capped at `max_items`.
- **AC5:** Given input that isn't a dict, or lacks the top-level lists, when validated, then the result is an empty
  `Extraction` and no exception is raised.
- **AC6:** Given a turn and a vocabulary snapshot, when the extractor builds its prompt, then the prompt contains the
  user text, the assistant text, every vocabulary class and relation type with its description, and instructions to
  reuse existing vocabulary, extract only facts stated or confirmed in the exchange, record who asserted each fact,
  and skip questions, hypotheticals and chit-chat.
- **AC7:** Given the extractor runs, when it calls the SDK, then the options use the configured
  `AGENT_KNOWLEDGE_MODEL`, `output_format` with `EXTRACTION_SCHEMA`, `max_turns=1`, no allowed tools and
  `setting_sources=[]`.
- **AC8:** Given the fake SDK returns a `ResultMessage` with structured output, when the extractor finishes, then it
  returns the validated `Extraction`. Given an SDK error, an error result or no structured output, then it raises
  one documented extractor error type and never returns partial, unvalidated data.
- **AC9:** Given the user text and the assistant text are both empty, when the extractor is asked to run, then it
  returns an empty `Extraction` without calling the SDK.
- **AC10:** Given `AGENT_KNOWLEDGE_MODEL` and `AGENT_KNOWLEDGE_MIN_CONFIDENCE` are unset, then the defaults are
  `claude-haiku-5-5` and `0.6`. Given overrides, they are used. Given a confidence that isn't a float in [0, 1], a
  `ValueError` names the variable and the bad value.
- **AC11:** One live test (`@pytest.mark.live`) extracts at least one entity and one relation from a short factual
  exchange, e.g. "Ana works at Acme in Cluj."

## Out of scope

- Neo4j writes, constraints, entity resolution (ITEM-6).
- Background worker, `send()` hook, tracing spans, enabling flag, queue settings (ITEM-7).
- Agent read tools and prompt guidance (ITEM-8).
- Consolidation and synonym merging (ITEM-9).
- REST or CLI changes.

## Clarifications (agreed)

- **Placement.** New package `src/streaming_agent/knowledge/`. `model.py` is pure (no SDK types, no I/O); only
  `extractor.py` imports `claude_agent_sdk`. Extractor options live in `extractor.py::extraction_options()`, not in
  `core/agent.py::build_options()` (that rule covers the conversational agent only).
- **AC7 fallback (approved).** Implement AC7 as written (`max_turns=1`, `tools=[]`). If the live run shows that this
  stops structured output from working, the developer may switch to `max_turns=2` and/or drop `tools=[]` (keeping
  `allowed_tools=[]`) and must report the change.
- **CLAUDE.md (approved).** Only the Layout section is edited: the `knowledge/` bullet and the two new settings.
- **Developer defaults (accepted).** `max_items` is a constructor parameter (`DEFAULT_MAX_ITEMS = 50`), not an env
  setting. No timeout and no tracing span in ITEM-5 (ITEM-7). Property values are scalars only. Diacritics are kept
  in `norm_name`. `asserted_by` is matched strictly. Duplicate (subject, predicate, object) relations are deduplicated.
  Errors raise a single `KnowledgeExtractionError` with no conversation text in the message.
