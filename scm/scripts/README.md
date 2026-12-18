# Scripts & Benchmarks

Quick index for the inference client and benchmark scripts. For full operational details (backend auto-start, logs, `policy.toml`, sticky `@agent` / `/bye` sessions, and troubleshooting), see the [Operations Runbook](../../docs/6-operations/runbook.md).

## Files

- **`inference_engine.py`** — Interactive client (`native_rust`, `llama_cpp`, `ollama`, `bench`, `team`) with workspace tools (`read_file`, `write_file`, `edit_file`, `list_files`, `git`, `gh`, `swartch`, `web_search`, `fetch_url`, `run_shell`).
- **`policy.toml`** — Declarative tool policies, read-only `git`/`gh` allowlists, and `ProjectManager` / `Architect` / `SeniorEngineer` role personas.
- **`benches/three_way_backend_bench.py`** — Automated 3-way multi-turn `tool_call` + dialogue benchmark harness.
- **`benches/ffi_bench.py`** — FFI C-ABI direct benchmark script.

## Quick Start

```bash
python3 scm/scripts/inference_engine.py
```

See the [Operations Runbook](../../docs/6-operations/runbook.md) for backend startup, log locations, deployment steps, and CLI flags.
