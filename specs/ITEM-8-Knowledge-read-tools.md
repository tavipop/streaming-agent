# ITEM-8: Knowledge read tools — let the agent answer from the ontology

## Original request

> Having the AI Agent which users can conversate with, implemented with claude-agent-sdk. I want to build based on
> user-assistant conversation a Graph Knowledge as an ontology the concepts and properties/relationships. I want to use
> this ontology to formalize the knowledge, instead of using prose.

Fourth of five items (ITEM-5 … ITEM-9) from the approved design
(`~/.claude/plans/having-the-ai-agent-temporal-panda.md`). This item delivers design step 6.

ITEM-5 to ITEM-7 write conversation knowledge into the Neo4j `knowledge` database. This item gives the
conversational agent read tools and system-prompt guidance, so it answers questions from that formal knowledge
instead of from prose. Consolidation follows in ITEM-9.

## Story

As a user of the agent (CLI or REST), I want the agent to look up facts learned in earlier conversations in the
knowledge graph and answer from them, so that its answers are grounded in the shared, formal knowledge base and say
when the knowledge isn't there.

## Design decisions (agreed with the user, carried over)

- **Shared knowledge base.** There is one knowledge base across all conversations, and every fact carries provenance:
  `asserted_by`, `confidence`, `count` and its sources.
- **Read-only access.** The agent only reads. Writes happen only through the ITEM-7 background pipeline.
- **Fully emergent schema.** The vocabulary keeps changing, so the agent must look at the current ontology before it
  queries.
- **Storage.** A separate Neo4j `knowledge` database (ITEM-6), next to the read-only retail graph (ITEM-2).

## Proposed scope

### Tools (in `tools/registry.py`, same pattern as `graph_tools()`)

- **`knowledge_schema`** (no arguments) returns the current ontology as JSON: `{classes, relation_types,
  property_keys, duration_ms}`.
  - `classes`: active `Class` nodes with `name`, `description`, `usage_count` and `superclasses` (their
    `SUBCLASS_OF` targets).
  - `relation_types`: active `RelationType` nodes with `name`, `description`, `domain`, `range` and `usage_count`.
  - `property_keys`: active `PropertyKey` names. The tool says that entity properties are stored as `prop_<key>`.
  - A short fixed description of the meta-model: `Entity`, `INSTANCE_OF`, the typed fact relationships and their
    provenance properties, `Source`/`MENTIONS`, and `POSSIBLY_SAME_AS`.
  - Ordered by `usage_count` descending and capped. The cap can reuse `AGENT_KNOWLEDGE_VOCAB_SIZE` or be a new
    setting; the developer proposes which.
  - This is read from the ontology nodes, not from APOC's structural schema.
- **`knowledge_query`** (`cypher: str`) runs ONE read-only Cypher query against the `knowledge` database.
  - It reuses `integrations/graph.py`: `GraphClient` with a second `GraphSettings` pointed at the `knowledge`
    database, the `validate_read_only()` guard, the READ access-mode session, row capping, `duration_ms` and the
    error shaping.
  - It returns the same JSON shape as `graph_query`: `{row_count, returned, truncated, duration_ms, rows}` or
    `{error, error_class}`.
  - The rows can contain knowledge-base content. That is expected for a read tool. Spans still record only metadata
    through `graph.result_attributes()`.
- **Registration.** Both tools are registered only when the knowledge read side is enabled (see Settings). They are
  auto-allowed as `mcp__agent_tools__knowledge_schema` and `mcp__agent_tools__knowledge_query`. The existing tools
  and the retail graph tools are unchanged.
- **Connection.** One client per process, connected lazily on first use, like `graph.shared_client`. Credentials come
  from the existing `NEO4J_*` settings, and the database from `AGENT_KNOWLEDGE_DATABASE`.

### Prompt guidance (appended in `build_options()`, like `graph.prompt_guidance`)

The guidance appended to the system prompt tells the agent to:

- use the knowledge graph for facts learned in earlier conversations (people, organisations, concepts and their
  relations), but not for the retail data, which keeps using the `graph_*` tools;
- always call `knowledge_schema` first, because the ontology evolves, and use only the classes, relation types and
  properties it returns;
- match entities through `norm_name` / `norm_aliases` (lowercase) or `name`, and classes through `INSTANCE_OF`;
- always add a LIMIT;
- answer only from returned rows and never invent facts;
- prefer facts with `asserted_by` containing `user` and a higher `confidence`, and say when a fact was asserted only
  by the assistant or has low confidence;
- say "not in the knowledge base" when nothing matches;
- on a query error, retry at most 2 times, then explain;
- if the knowledge database is unavailable, say so.

### Settings (`AgentConfig`)

- How the read side is enabled. The developer proposes one of these:
  - (a) the read tools follow `AGENT_KNOWLEDGE_ENABLED` and need `NEO4J_URI`;
  - (b) a separate `AGENT_KNOWLEDGE_TOOLS_ENABLED`, so the tools can be on without the ingest pipeline, or the other
    way round.

  Either way it is off by default, and turning it on without `NEO4J_URI` keeps it off with one warning.
- Row cap: reuse `AGENT_GRAPH_MAX_ROWS` / `AGENT_GRAPH_QUERY_TIMEOUT`, or add knowledge-specific settings. The
  developer proposes which. Any new setting follows the `AgentConfig` conventions and is listed in the `CLAUDE.md`
  Layout section.

### Observability

- Tool calls already appear as `execute_tool` spans through `TurnTracer`. Knowledge tool results get the same
  metadata-only attributes as the graph tools (`db.system.name`, `db.response.returned_rows`,
  `agent.graph.duration_ms`, `error.type`), plus a way to tell the two databases apart (e.g. `db.namespace`).
- Rows, schema content or Cypher are never recorded unless `AGENT_TRACE_CONTENT=1`.

## Acceptance criteria

- **AC1:** Given the knowledge read side is off (the default), when `build_options()` runs, then `knowledge_schema` /
  `knowledge_query` are not registered or allowed, the system prompt has no knowledge guidance, and no knowledge
  client is created.
- **AC2:** Given it is enabled but `NEO4J_URI` is unset, then it stays off and exactly one warning is logged.
- **AC3:** Given it is enabled with `NEO4J_URI`, when `build_options()` runs, then both tools are registered in the
  in-process MCP server, `mcp__agent_tools__knowledge_schema` and `mcp__agent_tools__knowledge_query` are in
  `allowed_tools`, and the knowledge guidance is appended to the system prompt. The retail graph tools and their
  guidance are unaffected, whether `NEO4J_URI` is set or not.
- **AC4:** Given an ontology with classes (including a `SUBCLASS_OF` pair), relation types and property keys, when
  `knowledge_schema` runs, then it returns active entries only, ordered by `usage_count` descending and capped, with
  descriptions, superclasses, domain and range, the property keys, the meta-model description and `duration_ms`.
  Merged entries (`status="merged"`, ITEM-9) are excluded.
- **AC5:** Given a read-only Cypher query, when `knowledge_query` runs, then it executes against the `knowledge`
  database in a READ session and returns `{row_count, returned, truncated, duration_ms, rows}`, capped at the
  configured row limit.
- **AC6:** Given a query that writes or calls a non-allow-listed procedure (`CREATE`, `MERGE`, `DELETE`, `SET`,
  `CALL apoc.merge…`, `CALL dbms…`, multiple statements), when `knowledge_query` runs, then it is rejected before
  execution with `{error, error_class: "GraphQueryRejected"}` and `is_error=True`, and nothing reaches the database.
- **AC7:** Given the knowledge database is unreachable or rejects credentials, when either tool runs, then it returns
  `{error: "…unavailable…", error_class}` with `is_error=True` and no credentials. The turn still completes, REST
  returns 200 and the session is kept.
- **AC8:** Given the guidance is enabled, then the system prompt contains every instruction listed under "Prompt
  guidance", including: schema first, use only returned vocabulary, LIMIT, prefer user-asserted and high-confidence
  facts, never invent, say when nothing matches, at most 2 retries, and keep using the `graph_*` tools for retail
  data.
- **AC9:** Given tracing is on, when a knowledge tool runs, then its `execute_tool` span has the metadata attributes
  and the database identifier, and no rows, schema content or Cypher unless `AGENT_TRACE_CONTENT=1`.
- **AC10:** Given new settings are introduced, then they have safe defaults, tests for the default, an override and
  invalid values, and an entry in the `CLAUDE.md` Layout section.
- **AC11:** The retail `graph_schema` / `graph_query` tools and the ITEM-7 ingest pipeline behave exactly as before.
  The knowledge client used for reading is never used to write.
- **AC12:** Unit tests call `tool.handler(...)` with fake backends. They make no network calls. One live test
  (`@pytest.mark.live`, needs `ANTHROPIC_API_KEY`) checks that the agent calls `knowledge_schema` before
  `knowledge_query` when asked about a remembered fact, using a fake backend.

## Out of scope

- Writing to the knowledge graph from the conversational agent (no `kg_assert` tool). Writes happen only through
  ITEM-7.
- Consolidation, merging and redirecting `MERGED_INTO` (ITEM-9).
- Natural-language-to-Cypher outside the agent (no second LLM). The agent writes the Cypher, as in ITEM-2.
- New REST routes or response fields.
- Injecting knowledge into the prompt automatically (retrieval without a tool call).

## Clarifications (agreed)

- **Branching (user).** Stacked on ITEM-7: `feat/item-8-knowledge-read-tools` is created from
  `feat/item-7-knowledge-pipeline`. PRs #12, #13 and #14 are not yet merged.
- **Enablement (user).** A separate flag, `AGENT_KNOWLEDGE_TOOLS_ENABLED`.
  - It is a bool, off by default, and accepts the same spellings and gives the same error as `AGENT_KNOWLEDGE_ENABLED`.
  - It needs `NEO4J_URI`. Without it, the read side stays off and exactly one warning is logged, even when both
    knowledge flags are set. The ITEM-7 warning becomes one combined message that still mentions `NEO4J_URI`.
  - New property `AgentConfig.knowledge_tools_active`.
- **Limits (user).** Reuse existing settings:
  - `knowledge_query` uses `AGENT_GRAPH_MAX_ROWS` and `AGENT_GRAPH_QUERY_TIMEOUT`.
  - Each `knowledge_schema` list is capped by `AGENT_KNOWLEDGE_VOCAB_SIZE`.
  - No new settings beyond the flag.
- **Span attribute (user).** Both retail `graph_*` and `knowledge_*` tool spans get `db.namespace` set to their
  database name. This is an additive observability attribute; the retail tool behaviour is unchanged.
  - `TurnTracer` takes an optional `db_namespaces` mapping, built by `StreamingAgent.send()` from the config.
  - Knowledge tools get the same metadata attributes as the graph tools, through `graph.result_attributes()`.
- **Developer design (accepted).**
  - **New module `knowledge/reader.py`** (no SDK types), holding:
    - `KnowledgeReader`;
    - the fixed ontology Cypher;
    - `META_MODEL` and `shape_ontology()`;
    - `reader_settings()` and `shared_reader()`, which is separate from `graph.shared_client` and from
      `KnowledgeStore`;
    - `prompt_guidance()`.
  - **Reading the ontology.** `knowledge_schema` reads it through a read-only `GraphClient` using a new
    `GraphClient.fetch()`. `fetch()` runs fixed, parameterized statements, each through `validate_read_only()`, in a
    READ session.
  - **Schema output.** It includes an additive `meta_model` key. Only `status = 'active'` entries are returned, ordered
    by `usage_count` descending, then name.
  - **Additive `GraphClient` options** (their defaults keep retail behaviour exactly as it is):
    - `unavailable_message`: the knowledge client uses "knowledge database unavailable";
    - `database_not_found_unavailable`: on for the knowledge client only;
    - `connect_neo4j(refresh_schema=…)`: the knowledge client passes `False`.
  - **Order.** Tools are ordered base, then graph, then knowledge. The knowledge guidance comes after the graph
    guidance.
  - **Known limit.** `db.index.fulltext.queryNodes` stays off the procedure allow-list, which is shared with retail.
    The agent matches on `norm_name` / `norm_aliases` instead.
- **CLAUDE.md.** Edit the Layout section only: the reader module, `AGENT_KNOWLEDGE_TOOLS_ENABLED`, and which settings
  are reused.
- **Gate 7.** It applies, because the change touches `tools/registry.py`, `build_options()` and `core/agent.py`.
  Without `ANTHROPIC_API_KEY` it is reported as NOT RUN.
