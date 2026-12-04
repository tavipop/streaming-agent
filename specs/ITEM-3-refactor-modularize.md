# ITEM-3: Modularize application

## Original request

I want to refactor the code base by defining sub-modules based on functionality and common architecture 
and design principles.

Identify sub-modules, move source python files to the corresponding sub-module.

Original acceptance criteria (as first submitted):

- Keep the functionality unchanged, just reorganize the code base
- Test should pass

## Agreed layout

```
src/streaming_agent/
  __init__.py          re-exports AgentConfig, StreamingAgent (unchanged public API)
  __main__.py
  config.py            stays top-level: shared settings, leaf module
  events.py            stays top-level: public AgentEvent contract, pure, leaf
  core/                agent runtime
    agent.py           ← agent.py
    sessions.py        ← sessions.py
  tools/               agent-facing MCP tools
    registry.py        ← tools.py
  integrations/        external back ends, no SDK types
    graph.py           ← graph.py
    news.py            ← news.py
  observability/
    tracing.py         ← observability.py
  interfaces/          front ends that only consume AgentEvents
    cli.py             ← cli.py
    server.py          ← server.py
```

Sub-package `__init__.py` files contain only a docstring.

### Dependency direction rules

A layer may import only from the layers listed before it. There must be no import cycles.

1. `config`, `events`: leaves (`events` imports only `claude_agent_sdk`).
2. `integrations.*`: no internal imports, no `claude_agent_sdk`.
3. `tools.*`: may import `config`, `integrations`.
4. `observability.*`: may import `events`, `integrations`.
5. `core.*`: may import all of the above; `core.sessions` may import `core.agent`.
6. `interfaces.*`: may import all of the above. Nothing imports `interfaces`.

## Acceptance criteria

- **AC1 (behaviour unchanged):** Given the reorganized package, when `uv run pytest` runs, then all
  226 existing tests pass, and test changes are limited to import statements / patch-target strings.
- **AC2 (layout):** Given the agreed layout, then every module lives at its new path, no old module
  files remain at the package root, and no old dotted path
  (`streaming_agent.(agent|tools|graph|news|observability|cli|server|sessions)` as modules) remains
  in `src/`, `tests/`, `pyproject.toml`, `README.md`, `CLAUDE.md` or `.claude/` (`specs/` excluded).
- **AC3 (dependency rules):** Given the dependency direction rules above, then no module imports
  from a higher layer and there are no import cycles. Verified by QA (no `tests/test_layout.py`).
- **AC4 (entry points):** Given `uv sync`, when `uv run streaming-agent`, `uv run streaming-agent-api`
  and `uv run python -m streaming_agent` are started, then each runs the same `main` as before.
- **AC5 (public API):** Given client code, then `from streaming_agent import AgentConfig, StreamingAgent`
  and `from streaming_agent.events import TextDelta` still work.
- **AC6 (REST contract):** Given `create_app()`, then the OpenAPI document (routes, status codes,
  `ChatResponse` schema) is identical before and after, and SSE output is unchanged.
- **AC7 (quality):** Given the change, then gates 1–6 pass, coverage is ≥ 89% (no drop from the
  baseline), and mypy strict and ruff are clean.
- **AC8 (history):** Given the moves were done with `git mv`, then git detects them as renames and
  `git log --follow` works on every moved file.
- **AC9 (live):** Given `ANTHROPIC_API_KEY` is set, then `uv run pytest -m live` passes; otherwise it
  is reported as not run.

## Decisions

- No backward-compatible shims for old import paths. Only the package root re-exports stay.
- Sub-package `__init__.py` files are docstring-only, with no re-exports.
- `tests/` stays flat; only import lines change.
- Path-only updates in `CLAUDE.md` (Layout incl. a new `integrations/news.py` entry, the tool
  convention line, the gate 7 file list) and in `.claude/agents/sdk-reviewer.md`, `qa.md`,
  `test-writer.md`, `.claude/commands/add-tool.md`, `feature.md`. `test-writer.md` notes the two
  test-file exceptions (`tools/registry.py` → `tests/test_tools.py`,
  `observability/tracing.py` → `tests/test_observability.py`).
- Accepted observable change: logger and tracer names derived from `__name__` change
  (`streaming_agent.agent` → `streaming_agent.core.agent`, `streaming_agent.sessions` →
  `streaming_agent.core.sessions`, `streaming_agent.server` → `streaming_agent.interfaces.server`).
  No code change; listed in the PR.

## Out of scope

- Moving the remaining direct `os.getenv` reads (server, tracing) into `AgentConfig`.
- Untracking `src/.DS_Store`.
