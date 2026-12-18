# Inference Client & Backend Benchmarks (`native_rust` vs `llama_cpp` vs `ollama`)

Unified interactive client and apples-to-apples benchmark suite targeting any OpenAI-compatible `/v1/chat/completions` endpoint.

## Scripts

- **`inference_engine.py`** — Single consolidated client supporting:
  - **Interactive arrow-key dropdowns (`↑`/`↓` + `Enter`, `←`/`→` pagination, `/` live search, `Backspace` edit, `Esc` back/clear, `1-9` quick select, graceful `Ctrl+C` exit; SS3 `OA`–`OD` sequences supported over SSH):**
    1. **Mode / Backend:** `native_rust`, `llama_cpp`, `ollama`, `bench`, `team`
       - **`native_rust` (`:8080`):** probes live `inf` servers on `127.0.0.1:8080..8085` (`/v1/models`, excluding `owned_by == "llamacpp"`), lists all local `*.gguf` models in `~/models` (or `LLMODEL_MODELS_DIR`, excluding `*-mmproj.gguf`), and includes known configured models (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M`, `qwen4-35b-a3b-q4_k_m`, `qwen3.8-flash-next-q4_k_m`). Selecting a running server connects directly (setting both `url` and `model`); selecting an offline local GGUF auto-starts `inf serve --model <gguf> --port <next_free_port>` and waits for `/health`.
       - **`llama_cpp` (`:8081`):** probes live `llama-server` on `http://127.0.0.1:8081/v1/chat/completions` (or `--llama-cpp-url`). If not running, selecting `llama_cpp` prompts for a local GGUF from `~/models` and auto-starts `llama-server -m <gguf> --port 8081 -c 4096` (searching `PATH`, `/usr/local/lib/ollama/llama-server`, and `~/.local/bin/llama-server`).
       - **`ollama` (`:11434`):** paginated, searchable dropdown of `ollama list` models at `http://127.0.0.1:11434/v1/chat/completions`. *(Note: on `vm540eatz`, `/etc/systemd/system/ollama.service.d/override.conf` sets `OLLAMA_KEEP_ALIVE=60s` and `OLLAMA_CONTEXT_LENGTH=32768`; running all 3 backends simultaneously on 94 GiB RAM can cause page-cache eviction during cold loads.)*
    2. **Team Split-Screen (`5) team` or `--team`):** pick `dialogue` (Project Manager directs $\rightarrow$ Agent A $\leftrightarrow$ Agent B) or `compare` (parallel side-by-side), then pick **any** backend + model/endpoint + role (defaults: `Architect` and `SeniorEngineer`, SWE Labs Rust `1.100.1` + `swarch` personas) + tool policy + workspace for Agent A (left pane) and Agent B (right pane) — same or different backends allowed. At the `PM>` prompt, typing `@` opens an interactive mention dropdown (`@<agent_a>`, `@<agent_b>`, `@all`) filtered as you type (`↑`/`↓` move, `Tab`/`Enter` insert, `Esc` dismiss). Starting with `@<name>` opens a sticky session (`PM (@<name>)> `) so subsequent messages go to that agent automatically until you type `/bye` (or `@<name> /bye`). Typing `@all <msg>` broadcasts to both and clears the sticky single-agent session.
    3. **Task Mode:** `chat / essay` (token-by-token SSE streaming, `max_tokens=4096` default) or `tool_call` (agentic loop with workspace tools, up to `6` rounds). Connection failures pause with `Press Enter to return to menu...` so errors remain visible.
    4. **Agentic Workspace:** defaults to `~/agentic_workspace/default`. Typing a folder name (e.g. `my-proj`) resolves under `~/agentic_workspace/<name>` (explicit `~/...` or `/...` paths are also accepted) and auto-creates the directory if missing.
    5. **Tools, Policies (`policy.toml`) & Live `[doing]` Status:**
       - Tool policies, `git`/`gh` read-only allowlists, and team role personas (`ProjectManager`, `Architect`, `SeniorEngineer`) are loaded from `scm/scripts/policy.toml` via stdlib `tomllib`.
       - `none`: chat only (no file, git/gh, or shell access)
       - `read_only`: `read_file`, `list_files`, read-only `git` (`status`, `log`, `diff`, `show`, `branch`, `tag`, `rev-parse`, `remote`, `ls-files`, `blame`, `describe`, `shortlog` — deletes blocked), read-only `gh` (`status`, `repo view/list`, `issue list/view/status`, `pr list/view/status/diff/checks`, `run list/view`, `release list/view`, `search`), `swartch`, `web_search`, `fetch_url`
       - `read_write`: `read_file`, `write_file`, `edit_file`, `list_files`, `git`, `gh`, `swartch`, `web_search`, `fetch_url` (sandboxed to workspace, `shell=False` for `git`/`gh`/`swartch`)
       - `full`: `read_write` + `run_shell` (sandboxed to workspace)
       - Tool binaries (`gh`, `swartch`, etc.) are resolved from `PATH`, `~/.local/bin`, and `~/.cargo/bin`.
       - Tool execution displays human-readable `[doing] <action>` status (e.g. `reading test.py`, `cloning <repo>`, `executing git status`, `executing gh issue list`, `running swartch ...`, `searching web for '...'`, `fetching https://...`) with a live spinner in `tool_call` mode and `-> <preview>` output in both `tool_call` and `team` modes.
  - **Benchmark Mode (`--bench` or menu option `4`):** sequential apples-to-apples comparison across backends with progress bar and `display` / `json` / `html` / `all` reports.

- **`benches/three_way_backend_bench.py`** — Automated 3-way multi-turn `tool_call` (`"hi"`, `"how you doing?"`) + `GET /v1/bench` + individual-agent `@Architect hi` / `@Reviewer hi` dialogue benchmark runner.
- **`benches/ffi_bench.py`** — FFI C-ABI direct benchmark script (moved from `examples/ffi/bench.py`).

## Backend Logs

- **`native_rust` (`inf serve`):** `~/infer_serve_<model_id>.log` (when auto-started by `inference_engine.py`); backend detection reads `/tmp/infer.log`.
- **`llama_cpp` (`llama-server`):** `~/llama_server_<port>.log` (e.g. `~/llama_server_8081.log`).
- **`ollama`:** `journalctl -u ollama`.

## Starting `inf serve`

`inf serve` reads defaults from `~/.config/llminference/application.toml` (or `XDG_CONFIG_HOME`) and accepts CLI overrides:

```bash
# Default config (e.g. :8080)
inf serve

# Serve a specific GGUF model on another port
inf serve --model ~/models/qwen4-35b-a3b-q4_k_m.gguf --port 8081

# Additional overrides
inf serve --backend native_rust --host 127.0.0.1 --port 8081 --max-concurrent 2
```

## Usage

### Interactive (recommended)
```bash
python3 inference_engine.py
```

### Non-Interactive CLI Usage

```bash
# Bench native_rust only (essay suite, display table)
python3 inference_engine.py --bench --bench-backends native_rust --report display

# Bench tool_call across all 3 backends with display + json + html reports
python3 inference_engine.py --bench --suite tool_call --bench-backends all --llama-cpp-url http://127.0.0.1:8081/v1/chat/completions --report all

# Single-backend non-interactive runs
python3 inference_engine.py --suite tool_call --backend native_rust --workdir ~/workspace/llmodel -p "Run pwd using run_shell"
python3 inference_engine.py --suite essay --backend ollama --model nvidia-nemotron-3.5-bolt-e4b-q8_0 --max-tokens 128

# 3-way multi-turn + WorkloadEngine /v1/bench + dialogue individual-agent suite
python3 scripts/benches/three_way_backend_bench.py --out /tmp/bench_3way_result.json

# FFI C-ABI benchmark
python3 scripts/benches/ffi_bench.py --count 10 --prompt "Hello" --json
```
