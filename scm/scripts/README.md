# Scripts & Benchmarks

Quick index for the inference client and benchmark scripts. For full operational details (backend auto-start, logs, `policy.toml`, sticky `@agent` / `/bye` sessions, and troubleshooting), see the [Operations Runbook](../../docs/6-operations/runbook.md).

## Files

- **`inference_engine.py`** — Interactive client (`native_rust`, `llama_cpp`, `ollama`, `bench`, `team`) with workspace tools (`read_file`, `write_file`, `edit_file`, `list_files`, `git`, `gh`, `swartch`, `web_search`, `fetch_url`, `run_shell`).
- **`session_log.py`** — Per-session audit log used by the client.
- **`sandbox.py`** — Runs the agent's commands with `bwrap` (package `bubblewrap`, required), limited to the workspace.
- **`policy.toml`** — Declarative tool policies, read-only `git`/`gh` allowlists, and `ProjectManager` / `Architect` / `SeniorEngineer` role personas.
- **`benches/three_way_backend_bench.py`** — Automated 3-way multi-turn `tool_call` + dialogue benchmark harness.
- **`benches/ffi_bench.py`** — FFI C-ABI direct benchmark script.
- **`tests/test_agent_tools.py`** — Regression tests for the agent tools (no model or network needed): `python3 scm/scripts/tests/test_agent_tools.py`.
- **`tests/test_sandbox.py`** — Checks that commands cannot reach files, secrets, processes or services outside the workspace.
- **`benches/agent_live_eval.py`** — Live pass/fail agent tasks, run in the client's sandbox: `python3 scm/scripts/benches/agent_live_eval.py --rounds 5 --out results.json` (`--self-test` checks the checkers without a model).

## Quick Start

```bash
python3 scm/scripts/inference_engine.py
```

See the [Operations Runbook](../../docs/6-operations/runbook.md) for backend startup, log locations, deployment steps, and CLI flags.
