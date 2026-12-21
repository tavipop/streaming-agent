# ITEM-7: Knowledge pipeline — extract and store every turn in the background

## Original request

> Having the AI Agent which users can conversate with, implemented with claude-agent-sdk. I want to build based on
> user-assistant conversation a Graph Knowledge as an ontology the concepts and properties/relationships. I want to use
> this ontology to formalize the knowledge, instead of using prose.

This is the third of five items (ITEM-5 … ITEM-9) from the approved design
(`~/.claude/plans/having-the-ai-agent-temporal-panda.md`). It delivers design steps 5 and 8. It connects the ITEM-5
extractor (`knowledge/extractor.py`) and the ITEM-6 store (`knowledge/store.py`) to the running agent, so that each
completed turn is turned into ontology facts in the background. Agent read tools and consolidation follow in ITEM-8
and ITEM-9.

## Story

As the operator of the agent, I want every successful user↔assistant turn to be extracted and written into the
knowledge graph in the background, without slowing down or failing the user's turn, so that the shared knowledge
base grows from real conversations.

## Design decisions (agreed with the user, carried over)

- **Shared knowledge base.** One knowledge base is shared across all conversations, and every fact keeps provenance
  (session, turn, who asserted it).
- **Background extraction.** Extraction runs in the background, so the user sees no added latency. Extraction or
  storage failures never surface in the user's turn.
- **Storage.** Facts go to a separate Neo4j `knowledge` database (ITEM-6).
- **Off by default.** The feature only runs when explicitly enabled, and it also needs `NEO4J_URI`.

## Proposed scope

### `KnowledgeWorker` (new, e.g. `src/streaming_agent/knowledge/worker.py`)

- One worker per process. It owns a bounded `asyncio.Queue` of `TurnRecord(session_id, turn, user_text,
  assistant_text, ts)` and **one** consumer task, so upserts are serialized. This avoids the duplicate-entity race
  noted in the ITEM-6 review (N5).
- `submit(record)` never blocks and never raises into the caller. When the queue is full, it drops the **oldest**
  record, logs a warning, and counts the drop.
- For each record, the consumer:
  1. reads the vocabulary snapshot with `store.vocabulary(config.knowledge_vocab_size)`;
  2. extracts with `KnowledgeExtractor.extract(Exchange(...), classes=…, relation_types=…)`, with a timeout;
  3. upserts with `store.upsert(extraction, TurnSource(session_id, turn, ts))`.
- **Failures:**
  - A failure in any step is logged and traced. Then the consumer moves on to the next record.
  - The worker never crashes.
  - Logs contain **only** `str(err)` and the error class, never `exc_info`, tracebacks or `__cause__` text. This
    follows the ITEM-5 review (N5) and the ITEM-6 review (N3): the chained exceptions can carry conversation
    content.
- Records with empty user and assistant text are skipped before anything is extracted.
- **Lifecycle:**
  - `start()` and `async stop(timeout)`.
  - `stop()` stops accepting new records and drains the queue until the timeout.
  - Records left after the timeout are dropped and logged as a count.
  - It then closes the store (`KnowledgeStore.close()`).
- The extractor, the store, the clock and the timeout are injected, so tests use fakes.

### Hook into the turn

- `StreamingAgent.send()` collects the assistant's final text for the turn. It uses the same text the front ends
  show, and doesn't double-count `StreamEvent` deltas and `AssistantMessage`s.
- After a **successful** turn, it submits a `TurnRecord` to the worker. A turn that hit the `max_turns` cap but has
  text counts as successful.
- Nothing is submitted when the turn raised, was interrupted or cancelled, or produced a model error.
- `session_id` and `turn` must be stable per conversation:
  - REST uses the `SessionManager` session id.
  - The CLI generates an id once per REPL run.
  - `turn` is a 0-based counter per session.
  - The developer decides how these reach `StreamingAgent` (e.g. a constructor argument or a submit callback). It
    must not change `build_options()` or the SDK options.
- The REST contract (`ChatResponse`, SSE events and routes) is unchanged.

### Wiring and lifecycle

- **CLI:** when the feature is enabled, create the worker at REPL start and stop it (drain) on exit.
- **REST:** create the worker in the FastAPI lifespan. Pass it to `SessionManager` and on to each agent. Stop it on
  shutdown after `close_all()`.
- When disabled (the default), no worker, extractor, store or driver is created, and behaviour is identical to today.

### Settings (`AgentConfig`)

| Setting | Default | Rules |
|---|---|---|
| `AGENT_KNOWLEDGE_ENABLED` | off | Boolean. The feature runs only when it is on **and** `NEO4J_URI` is set. If it is on without `NEO4J_URI`, log one warning and stay off. |
| `AGENT_KNOWLEDGE_QUEUE_SIZE` | 100 | Positive int. |
| `AGENT_KNOWLEDGE_EXTRACT_TIMEOUT` | 60 s | Positive float. Timeout for one extraction call. |
| `AGENT_KNOWLEDGE_DRAIN_TIMEOUT` | 10 s | Positive float. Time allowed for draining on shutdown. |

All four are listed in the `CLAUDE.md` Layout section.

### Observability

- One `knowledge.ingest` span per processed record. It is a root span, linked to the turn span if that is practical.
- **Attributes** (counts only):
  - entities created and reused
  - relations created, updated and skipped
  - new classes and new relation types
  - extract and upsert durations
  - `error.type` on failure
- **Content:** no conversation content, entity names or Cypher unless `AGENT_TRACE_CONTENT=1`, and even then only
  truncated user and assistant text, as `TurnTracer` already does.
- **Status:** an ERROR status on failure. The user's turn span is never marked as an error because of the knowledge
  pipeline.
- Queue drops are recorded as an attribute or event on the next span, or as a log line. The developer chooses.

## Acceptance criteria

- **AC1:** Given `AGENT_KNOWLEDGE_ENABLED` is unset, when the CLI or REST API starts, then no worker, extractor, store
  or Neo4j driver is created and turn behaviour is unchanged.
- **AC2:** Given `AGENT_KNOWLEDGE_ENABLED=1` but `NEO4J_URI` unset, when the config is loaded, then the feature is off
  and exactly one warning is logged.
- **AC3:** Given the feature is enabled, when a turn completes successfully, then exactly one `TurnRecord` with the
  user text, the assistant's final text, the stable session id and the turn index is submitted. The assistant text is
  not duplicated by partial stream events.
- **AC4:** Given a turn raises, is cancelled, or has a model error, then nothing is submitted. Given a turn ends at the
  `max_turns` cap with text, then it is submitted.
- **AC5:** Given two turns in the same session, then their records have the same session id and turn indexes 0 and 1.
  Two different REST sessions have different session ids.
- **AC6:** Given a submitted record, when the worker processes it, then it calls `store.vocabulary(vocab_size)`, then
  `extractor.extract(...)` with that vocabulary, then `store.upsert(extraction, TurnSource(...))`, in that order.
- **AC7:** Given several records are submitted, then they are processed one at a time, in submission order.
- **AC8:** Given the queue is full, when another record is submitted, then the oldest queued record is dropped, a
  warning is logged, `submit` returns immediately, and the caller's turn is unaffected.
- **AC9:** Given the extractor raises, times out, or the store raises, then the error is logged with only its class and
  `str(err)` (no traceback or cause text), the span is marked ERROR, the worker keeps processing later records, and the
  user's turn and REST response are unaffected.
- **AC10:** Given a record with empty user and assistant text, then the extractor and store are not called.
- **AC11:** Given records are queued, when `stop(timeout)` is called, then they are drained until the timeout. Records
  still queued after that are dropped and logged as a count, and the store is closed. After `stop`, `submit` is a
  no-op.
- **AC12:** Given tracing is on, when a record is processed, then a `knowledge.ingest` span exists with the count
  attributes and durations. It records no conversation content unless `AGENT_TRACE_CONTENT=1`.
- **AC13:** Given the new settings are unset, then the defaults are off, 100, 60 and 10. Given overrides, they are
  used. Given invalid values, a `ValueError` names the variable and the bad value.
- **AC14:** The REST contract is unchanged. Existing REST, CLI, session and agent tests pass without modification,
  except for fakes that must accept the new optional collaborator.
- **AC15:** Unit tests use fakes for the extractor, store and clock. They make no network calls and use no real
  sleeps. One live test (`@pytest.mark.live`, needing `ANTHROPIC_API_KEY`) runs a real turn with a fake store and
  checks that a record reaches extraction.

## Out of scope

- Agent read tools (`knowledge_schema` / `knowledge_query`) and prompt guidance (ITEM-8).
- Consolidation and merging (ITEM-9).
- Persisting the queue across restarts, retrying failed records, or running several worker processes.
- Changes to the extractor or store behaviour beyond what wiring needs. Open notes on them (the `usage_count`
  idempotency, the empty `Source` on a filtered extraction) stay out of scope unless the developer finds them
  blocking.
- New REST routes or response fields.

## Clarifications (agreed)

- **Branching (user).** Stacked on ITEM-6: `feat/item-7-knowledge-pipeline` is created from
  `feat/item-6-knowledge-store`. PRs #12 and #13 are not yet merged.
- **No blocking questions.** The developer's proposed decisions below were accepted as the defaults.
  - **Wiring.** `StreamingAgent(config, *, knowledge=None, session_id=None)`.
    - The agent owns a 0-based turn counter. It goes up on every `send()`, so skipped turns leave gaps.
    - `SessionManager` passes its session id and the sink. It calls the factory as `factory(config)` when knowledge
      is off, so existing fakes are unchanged.
    - The CLI agent generates one uuid per REPL run.
    - `build_options()` is untouched.
  - **Final text.** A pure `events.final_text(finished, deltas)` gives the text: `TurnFinished.result`, otherwise the
    joined `TextDelta`s. REST and the agent share it.
  - **Interrupt.** `TurnFinished.interrupted` comes from `terminal_reason`, with an `interrupt()` flag as fallback.
    `TurnFinished.interrupted` is internal only, not part of the REST contract.
  - **When a record is submitted.** Nothing is submitted when:
    - the turn raises,
    - the generator is closed or cancelled early,
    - the turn is interrupted,
    - there is an `LlmError`,
    - there is an error result without `max_turns`,
    - the turn hits `max_turns` with no text.

    Records with empty text are dropped in `submit()`.
  - **Tracing.**
    - `knowledge.ingest` is a root span, with a `Link` to the turn span through a new `TurnTracer.span_context`.
    - On failure it gets `error.type` and ERROR status. `record_exception` is never called.
    - The number of queue drops since the previous span is recorded as `knowledge.queue.dropped`, and each drop also
      gets a WARNING log line.
  - **Logging.** `log.warning("knowledge ingest failed (%s: %s)", class, err)`, never with `exc_info`.
  - **Lifecycle.**
    - REST: the worker is built in the lifespan through an injectable `knowledge_factory=build_worker`. On shutdown,
      `close_all()` runs first, then `worker.stop(drain_timeout)`.
    - CLI: the worker is started in `repl()` and stopped in `finally`.
    - A record still in flight at the drain timeout is cancelled and counted as dropped.
    - A failure while closing the store is logged and never raised.
  - **Settings.** `AGENT_KNOWLEDGE_ENABLED` accepts `1/0/true/false/yes/no/on/off`, case-insensitive. A blank value
    gives the default.
  - **Store.** The worker uses `shared_store(...)`, so ITEM-8 can reuse the same driver.
- **Gate 7.** It applies, because the change touches `core/agent.py` and `events.py`. Without `ANTHROPIC_API_KEY`
  it is reported as NOT RUN.
