# ITEM-6: Knowledge store — persist the ontology in Neo4j

## Original request

> Having the AI Agent which users can conversate with, implemented with claude-agent-sdk. I want to build based on
> user-assistant conversation a Graph Knowledge as an ontology the concepts and properties/relationships. I want to use
> this ontology to formalize the knowledge, instead of using prose.

Second of five items (ITEM-5 … ITEM-9) from the approved design
(`~/.claude/plans/having-the-ai-agent-temporal-panda.md`). This item delivers design steps 1 and 4: the Neo4j
meta-model and the write store that persists an `Extraction` (from ITEM-5, `knowledge/model.py`). The background
worker, agent read tools and consolidation follow in ITEM-7 … ITEM-9.

## Story

As the operator of the agent, I want validated extractions to be written into a dedicated Neo4j `knowledge` database
as an ontology (classes, relation types, property keys) plus facts (entities and typed relationships) with provenance,
so that knowledge learned in conversations is stored formally and can later be queried and consolidated.

## Design decisions (agreed with the user, carried over)

- One shared domain knowledge base across all conversations; every fact keeps provenance (session, turn, who asserted it).
- Fully emergent schema: new classes and relation types are created as they appear. Drift is cleaned up later by
  consolidation (ITEM-9), so this item never guesses merges.
- Storage: Neo4j, a separate `knowledge` database, write-enabled, next to the read-only retail database. Reuses
  `NEO4J_URI` / `NEO4J_USERNAME` / `NEO4J_PASSWORD`.

## Proposed scope

### Meta-model (one graph, two layers)

```
Ontology (TBox)                                    Facts (ABox)
(:Class {name, description, status, usage_count,   (:Entity {id, name, norm_name, aliases[], <properties>,
   created_at})                                       created_at, updated_at})
(:Class)-[:SUBCLASS_OF]->(:Class)                  (:Entity)-[:INSTANCE_OF]->(:Class)
(:RelationType {name, description, domain[],       (:Entity)-[:<RELATION_TYPE> {confidence, count,
   range[], status, usage_count, created_at})         asserted_by[], first_seen, last_seen, sources[]}]->(:Entity)
(:PropertyKey {name, usage_count})                 (:Source {id, session_id, turn, ts})-[:MENTIONS]->(:Entity)
```

- Instance relations are native Neo4j relationship types (e.g. `WORKS_AT`), each with a matching `(:RelationType)` node.
  The type name always comes from `normalize_relation_type` (`^[A-Z][A-Z0-9_]{1,40}$`) and is re-checked before it
  is used in Cypher. The developer picks the mechanism: Neo4j 5.26+ dynamic types (`$(type)`), or
  `apoc.merge.relationship`. Say which one, and what it needs from the server.
- `status` is `active` for everything this item creates. `merged` / `[:MERGED_INTO]` are reserved for ITEM-9.
- Entity `properties` from the extraction are stored as node properties, with a prefix or a map so they can't
  overwrite reserved keys (`id`, `name`, `norm_name`, …). The developer picks one and says which.

### Code

- New module `src/streaming_agent/knowledge/store.py`. No SDK types. Imports from `knowledge/model.py` are allowed.
  - `KnowledgeSettings` (uri, username, password, database, timeout_s).
  - `TurnSource(session_id, turn, ts)`: provenance for one upsert.
  - `KnowledgeStore`:
    - lazy connect, one driver per process
    - blocking calls run in a thread (like `integrations/graph.py::GraphClient`)
    - the driver factory and the clock are injected for tests
    - `async ensure_schema()`: idempotent constraints and indexes. Unique `Class.name`, `RelationType.name`,
      `PropertyKey.name`, `Entity.id` and `Source.id`, plus a fulltext index on `Entity.name` and `Entity.aliases`.
      Runs once per process, before the first write.
    - `async upsert(extraction, source) -> UpsertResult` (counts: entities created and reused, relations created and
      updated, new classes, new relation types). One write transaction.
    - `async vocabulary(limit) -> (classes, relation_types)`: `list[VocabularyEntry]`, active only, ordered by
      `usage_count` descending. The extractor uses this as its vocabulary snapshot.
- Upsert rules:
  1. MERGE `Class`, `RelationType` and `PropertyKey`. A new node takes the extractor's description. An existing
     non-empty description is never overwritten. Increment `usage_count`. Add the observed subject and object classes
     to the relation type's `domain` and `range`, without duplicates.
  2. `SUBCLASS_OF` between the classes (MERGE). A pair that would form a direct 2-cycle is skipped.
  3. **Entity resolution:**
     - reuse an existing entity whose `norm_name` matches and whose class is the same (via `INSTANCE_OF`), or whose
       `aliases` contain the normalized name, again within the same class
     - otherwise create a new entity with a generated `id`
     - merge aliases, without duplicates
     - fulltext near-matches (different class, or a similar name) do **not** merge. They get
       `[:POSSIBLY_SAME_AS {score}]` for ITEM-9.
  4. MERGE relations by (subject, type, object):
     - increment `count`
     - keep the max `confidence`
     - union `asserted_by` and `sources`, without duplicates
     - set `first_seen` and `last_seen`
  5. MERGE `(:Source)` by its id (session and turn), with `MENTIONS` to every entity the upsert touched.
- Write Cypher is fixed and parameterized. LLM text only goes in as parameters, never into the query string (the
  validated relation type name is the only exception).
- Errors: one `KnowledgeStoreError` type. An unreachable DB or failed auth gives a clear "unavailable" message. The
  message never contains conversation content. An empty `Extraction` is a no-op that doesn't connect.
- Settings in `AgentConfig`: `AGENT_KNOWLEDGE_DATABASE` (default `knowledge`) and `AGENT_KNOWLEDGE_VOCAB_SIZE`
  (default `100`, positive int). Connection settings come from the existing `NEO4J_*` settings.
- Not wired into `StreamingAgent`, the CLI or REST, and not called from the extractor. ITEM-7 does that.

## Acceptance criteria

- **AC1:** Given a new database, when `ensure_schema()` runs twice, then every constraint and index listed above
  exists and the second run neither fails nor creates duplicates.
- **AC2:** Given an `Extraction` with new classes, relation types and property keys, when `upsert` runs, then each
  becomes a node with `status="active"`, its description, and `usage_count=1`. Running it again raises `usage_count`
  and keeps the first non-empty description.
- **AC3:** Given a relation whose subject is a `Person` and whose object is a `Company`, when it is upserted, then
  `RelationType.domain` contains `Person` and `range` contains `Company`, with no duplicates after repeated upserts.
- **AC4:** Given a subclass pair `Laptop → Product`, when upserted, then `(:Class {name:"Laptop"})-[:SUBCLASS_OF]->
  (:Class {name:"Product"})` exists once. A later `Product → Laptop` pair is skipped.
- **AC5:** Given an entity `"The Acme, Inc."` of class `Company` already exists, when an extraction mentions
  `"Acme Inc"` as a `Company`, then the existing entity is reused and no second one is created. A `Person` named
  `"Acme Inc"` creates a new entity and does not reuse the company.
- **AC6:** Given an existing entity has the alias `"ACME"`, when an extraction names a `Company` `"acme"`, then the
  existing entity is reused.
- **AC7:** Given a fulltext near-match that isn't an exact or alias match (e.g. a different class), when upserted,
  then a new entity is created and linked with `[:POSSIBLY_SAME_AS {score}]`. They are never merged.
- **AC8:** Given the same (subject, predicate, object) arrives from two turns, when both are upserted, then there is
  one relationship with:
  - `count=2`
  - `confidence` = the max of the two
  - `asserted_by` and `sources` holding the union, without duplicates
  - `first_seen` ≤ `last_seen`
- **AC9:** Given an upsert, when it finishes, then a `Source` node exists for (session_id, turn) with `MENTIONS` to
  every entity the upsert touched. Re-upserting the same turn doesn't create a second `Source`.
- **AC10:** Given entity properties whose keys clash with reserved names, when stored, then reserved fields (`id`,
  `name`, `norm_name`, …) are never overwritten.
- **AC11:** Given a relation type name that fails the `^[A-Z][A-Z0-9_]{1,40}$` re-check, when an upsert is attempted,
  then that relation is skipped and no Cypher with that name runs. Every other value reaches Cypher only as a parameter.
- **AC12:** Given one upsert, when any statement in it fails, then nothing from that upsert is committed (one write
  transaction), and the call raises `KnowledgeStoreError`.
- **AC13:** Given the database is unreachable or rejects the credentials, when any store call runs, then it raises
  `KnowledgeStoreError` with an "unavailable" message and no conversation content. The next call tries to connect again.
- **AC14:** Given an empty `Extraction`, when `upsert` runs, then it returns zero counts without connecting.
- **AC15:** Given classes and relation types with different `usage_count`s, when `vocabulary(limit)` runs, then it
  returns at most `limit` active entries of each kind, ordered by `usage_count` descending, as `VocabularyEntry`s.
- **AC16:** Given `AGENT_KNOWLEDGE_DATABASE` and `AGENT_KNOWLEDGE_VOCAB_SIZE` are unset, then the defaults are
  `knowledge` and `100`. Given overrides, they are used. Given an invalid vocab size (non-integer or < 1), a
  `ValueError` names the variable and the bad value.
- **AC17:** Unit tests use a fake driver or session that records Cypher and parameters. No test hits Neo4j or the
  network.

## Out of scope

- Calling the extractor, the background worker, the `send()` hook, enabling flags, queue settings and tracing spans
  (ITEM-7).
- Agent read tools (`knowledge_schema` / `knowledge_query`) and prompt guidance (ITEM-8).
- Merging classes, relation types or entities, resolving `POSSIBLY_SAME_AS`, or setting `status="merged"` (ITEM-9).
- Creating the `knowledge` database itself, docker-compose, or seed data. As with ITEM-2, an existing database is
  assumed.
- REST or CLI changes.

## Clarifications (agreed)

- **Branching (user).** Stacked on ITEM-5: `feat/item-6-knowledge-store` is created from
  `feat/item-5-ontology-model-extractor` (PR #12 not yet merged).
- **Relationship types (user).** `apoc.merge.relationship`, with the type passed as a parameter, so no LLM-derived
  text is ever put in a query string. `ensure_schema()` checks `apoc.version()` and fails with a clear
  `KnowledgeStoreError` if APOC is missing.
- **Relationship `count` (user).** +1 only when the source turn is not already in `r.sources`, so re-upserting the
  same turn is idempotent. AC8 still holds: two different turns give `count=2`.
- **Live Neo4j test (user).** Add an opt-in test, marked `live`, that runs only when `NEO4J_URI` and a throwaway
  `KNOWLEDGE_TEST_DATABASE` are set, and wipes that database. `KNOWLEDGE_TEST_DATABASE` is read only in the test, not
  in `AgentConfig`. It is not a quality gate.
- **Dependency (user).** Add `neo4j>=6.4.1` as a direct dependency with `uv add`, because `store.py` uses the driver
  API directly.
- **CLAUDE.md (user).** Edit the Layout section only: a `knowledge/store.py` bullet, `AGENT_KNOWLEDGE_DATABASE` and
  `AGENT_KNOWLEDGE_VOCAB_SIZE`.
- **Fixes after review/QA round 1 (user).**
  - A relation whose subject and object resolve to the same stored entity is skipped and counted in `relations_skipped` (QA D1).
  - A subclass pair with `sub == super` is skipped in the store too (QA D2).
  - Relation types that collide with the meta-model's own links (`INSTANCE_OF`, `SUBCLASS_OF`, `MENTIONS`,
    `POSSIBLY_SAME_AS`, `MERGED_INTO`) are skipped and counted in `relations_skipped`. No `RelationType` node is
    created for them (review N2).
  - The driver gets `connection_timeout` and `connection_acquisition_timeout` equal to `timeout_s` (review N4).
- **Developer defaults (accepted).**
  - Entity properties are flat `prop_<key>` node properties, and the latest value wins.
  - Extra fields: `Entity.status`, `Entity.norm_aliases[]`, `PropertyKey.status` and `PropertyKey.created_at`.
  - `usage_count` goes +1 per upsert that uses the item.
  - When several entities match, the oldest one is reused.
  - Near-matches are checked only for newly created entities: top 3 hits above a minimum score set as a module
    constant.
  - The timeout reuses `AGENT_GRAPH_QUERY_TIMEOUT`, and the driver's `max_transaction_retry_time` is set to the same
    value.
  - `UpsertResult` gets an extra field, `relations_skipped`.
  - `evidence` is not persisted.
  - `TurnSource` validates its input, and `KnowledgeSettings.password` is excluded from `repr`.
  - The upsert runs as small fixed statements in one managed write transaction, and Python decides how each entity
    is resolved.
