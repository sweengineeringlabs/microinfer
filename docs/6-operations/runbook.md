# Microinfer Operations Runbook

Operational guide for running, benchmarking, and managing the three inference backends (`native_rust`, `llama_cpp`, `ollama`) and the interactive agent client (`scm/scripts/inference_engine.py`).

## 1. Backends & Endpoints

| Backend | Default Endpoint | Binary / Service | Auto-Start Behavior | Log Path |
|---|---|---|---|---|
| `native_rust` | `http://127.0.0.1:8080/v1/chat/completions` | `inf serve` (`PATH` or `~/.local/bin/inf`) | Selecting an offline local GGUF starts `inf serve --model <gguf> --port <next_free_port>` and waits for `/health`. Probes `127.0.0.1:8080..8085`, excluding `owned_by == "llamacpp"`. | `~/infer_serve_<model_id>.log` (detection reads `/tmp/infer.log`) |
| `llama_cpp` | `http://127.0.0.1:8081/v1/chat/completions` | `llama-server` (`PATH`, `/usr/local/lib/ollama/llama-server`, or `~/.local/bin/llama-server`) | Selecting `llama_cpp` when `:8081` is offline prompts for a local GGUF from `~/models` and starts `llama-server -m <gguf> --port 8081 -c <ctx_size>` (`ctx_size = 1048576` in `scm/scripts/policy.toml`, or `--ctx-size`). | `~/llama_server_<port>.log` |
| `ollama` | `http://127.0.0.1:11434/v1/chat/completions` | `ollama serve` (systemd service) | Lists models via `http://127.0.0.1:11434/api/tags` in a paginated, searchable dropdown. | `journalctl -u ollama` |

### Starting `inf serve` Manually

```bash
# Default config (~/.config/llminference/application.toml or XDG_CONFIG_HOME)
inf serve

# Explicit model and port
inf serve --backend native_rust --port 8080 --model ~/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf

# Additional overrides
inf serve --backend native_rust --host 127.0.0.1 --port 8081 --max-concurrent 2
```

> **Note (`vm540eatz`):** `/etc/systemd/system/ollama.service.d/override.conf` sets `OLLAMA_KEEP_ALIVE=60s` and `OLLAMA_CONTEXT_LENGTH=32768`. Running `inf` (~57 GB RSS), `llama-server` (~24 GB RSS, not measured again at `ctx_size = 1048576`), and Ollama (~24 GB model) concurrently on 94 GiB RAM causes page-cache eviction during Ollama cold reloads (~19–24s vs ~0.2s when warm). `/tmp` is `tmpfs` (in RAM) — remove stale `/tmp/*.gguf` files if swap fills up.

### Deploying Updated `inf` Binary

Always update the installed binary after a release build so `inference_engine.py` does not launch a stale copy:

```bash
cargo build --manifest-path scm/main/Cargo.toml --release --bin inf
pkill -x inf || true
cp -f scm/main/target/release/inf ~/.local/bin/inf
chmod +x ~/.local/bin/inf
```

## 2. Interactive Client (`inference_engine.py`)

```bash
python3 scm/scripts/inference_engine.py
```

### Navigation & Error Handling
- `↑`/`↓` move, `←`/`→` page, `/` live search, `Backspace` edit, `Esc` back/clear, `1–9` quick select, `Ctrl+C` exit (CSI `[A`–`[D` and SSH SS3 `OA`–`OD` supported).
- Connection errors pause with `Press Enter to return to menu...` so error text stays visible.

### Task Modes
- **`chat / essay`:** live SSE token streaming (`max_tokens=4096` default from `policy.toml` `[runtime].max_tokens`, overridable via `--max-tokens`).
- **`tool_call`:** agentic loop (up to `6` rounds) with workspace tools and live `[doing] <action> -> <preview>` output. Buffers each turn through `strip_think()` so `<think>...</think>` reasoning never leaks.
- **`bench` (`--bench`):** sequential apples-to-apples comparison across backends with `display` / `json` / `html` / `all` reports.
- **`team` (`--team`):** 2-agent split-screen (`dialogue` or `compare`), clean headers (`@<Role> [<policy> | <backend>]`). Buffers each turn through `strip_think()` and runs up to `[runtime] team_max_rounds` (`10`) tool rounds; if rounds are exhausted, sends one final `no_tools=True` request asking for the `Done:` / `Verified:` / `Blocked:` summary and emits an explicit error if the model returns empty content.

### Team Split-Screen Controls (`PM>`)
- User role is **`ProjectManager`** (`PM>` prompt).
- Default team roles: **`Architect`** (Agent A) and **`SeniorEngineer`** (Agent B) — SWE Labs **Rust `1.100.1` + `swarch` 4.0** personas.
- Typing `@` opens a filterable mention dropdown (`@<agent_a>`, `@<agent_b>`, `@all`): `↑`/`↓` move, `Tab`/`Enter` insert, `Esc` dismiss.
- **Sticky sessions:** `@Architect` (or `@Architect <msg>`) switches the prompt to `PM (@Architect)> ` so subsequent messages route there automatically.
  - `/bye` — ends the current sticky session.
  - `@<name> /bye` — ends that specific agent's session.
  - `@all <msg>` — broadcasts to both agents and clears the sticky single-agent session.
  - `Esc` — stops active generation; `/clear` — resets panes and history; `/back` — returns to menu; `/quit` — exits.
- **Scrollback:** `PgUp`/`PgDn` (page), `↑`/`↓` (line, when `@` dropdown is closed), `Home`/`End` (top/bottom). Scrolls the active sticky-session pane (`@Architect` or `@SeniorEngineer`), or both panes when no sticky session is active. Pane headers show `↑<offset>/<max>` when scrolled up.

### Token & Context Configuration
- **`llama_cpp` context window (`-c`):** set `[llama_cpp] ctx_size = 1048576` in `scm/scripts/policy.toml` or pass `--ctx-size <N>` (applies when `inference_engine.py` auto-starts `llama-server`). A larger window needs more memory; if `llama-server` cannot start or the machine swaps, pass a smaller `--ctx-size`.
- **Max output tokens per turn:** set `[runtime] max_tokens = 4096` in `scm/scripts/policy.toml` or pass `--max-tokens <N>`.
- **Team max tool rounds:** set `[runtime] team_max_rounds = 10` in `scm/scripts/policy.toml`.
- **Shell command time limit:** set `[runtime] shell_timeout = 600` (seconds) in `scm/scripts/policy.toml`. On timeout the command and its child processes are stopped.
- **Request time limit:** set `[runtime] turn_timeout = 1800` (seconds). A single-agent request that passes it stops using tools and reports what is unresolved.
- **Destructive commands:** deleting or force-overwriting commands (`rm`, `find -delete`, `git reset --hard`, forced pushes, ...) ask for `y` first. With `-p` and in team mode they are refused; `--allow-destructive` skips the question in single-agent mode. This is pattern matching, so it cannot see inside scripts: it is a safety net for the workspace itself.
- **Sandbox:** `run_shell`, `git`, `gh` and `swartch` run in `bwrap` (install the `bubblewrap` package; without it commands are refused). They see the system's programs, the workspace, and the paths listed in `[sandbox]` in `scm/scripts/policy.toml`; the rest of your home folder, your environment variables, other processes and service sockets are hidden.
  - **Kept changes:** only those in the workspace and in `writable` paths. Background processes end with the command that started them.
  - **Workspace inside a repository:** the rest of that repository can be read but not changed. Your home folder cannot be the workspace.
  - **Cargo:** already downloaded crates work. To let the agent download new ones, add `~/.cargo/registry` and `~/.cargo/git` to `writable`.
  - **Pushing:** git has no login by default. To allow pushes over https, add `~/.config/gh` to `git` in `[sandbox.tools]`; programs planted in the repository's git settings can then read that login.
  - **Network:** on by default, including servers on this machine. `network = false` turns it off for these four tools.
- **False success claims:** if the last shell command of a turn failed but the answer says it succeeded, the client sends the answer back once for correction and prints `[correcting]`.
- **Session logs:** single-agent and team sessions write JSON lines (prompts, replies, tool calls, exit codes, errors) to `~/.local/state/microinfer/sessions/`, readable only by you. Configure `[logging]` (`enabled`, `dir`, `retention_days`) in `scm/scripts/policy.toml`. Common secret formats are masked, but masking is best effort: treat the files as sensitive. Benchmark runs are not logged.
- **`ollama` context window:** `OLLAMA_CONTEXT_LENGTH=32768` in `/etc/systemd/system/ollama.service.d/override.conf`.
- **`native_rust` context window:** uses the loaded model's max sequence length (no client cap). Multi-turn tool history is rendered in XML `<tool_call><function=...>` layout with `<tool_response>` blocks matching the model's chat template and tools prompt.

## 3. Agentic Workspace, Policies & Tools

### Workspace
- Defaults to `~/agentic_workspace/default`.
- Entering a relative folder name (e.g. `my-proj`) resolves to `~/agentic_workspace/my-proj` and auto-creates it; explicit `~/...` or `/...` paths are also accepted.

### Policy Configuration (`scm/scripts/policy.toml`)
Tool policies, read-only CLI allowlists, and role personas are loaded declaratively from `scm/scripts/policy.toml` via stdlib `tomllib`:

| Policy | Allowed Tools |
|---|---|
| `none` | *(chat only)* |
| `read_only` | `read_file`, `list_files`, read-only `git`, read-only `gh`, `swartch`, `web_search`, `fetch_url` |
| `read_write` | `read_file`, `write_file`, `edit_file`, `list_files`, `git`, `gh`, `swartch`, `web_search`, `fetch_url` |
| `full` | `read_write` + `run_shell` |

- `git`, `gh`, and `swartch` execute with `shell=False` and `cwd=workdir`.
- `swartch` vocabulary path is configured under `[swartch] vocabulary = "~/workspace/swarch/scm/main/config/vocabulary.toml"` in `policy.toml` and auto-injected when `--workspace` is passed without `--vocabulary`.
- `[roles.common] report_reminder` is appended to a copy of the last user message on each team turn so the model finishes with `Done:` / `Verified:` / `Blocked:` without bloating stored conversation history.
- Tool binaries are resolved from `PATH`, `~/.local/bin`, and `~/.cargo/bin` (e.g. `gh` in `~/.local/bin/gh`, `swartch` in `~/.cargo/bin/swartch`).
- **Installing `swartch`:**
  ```bash
  git clone --depth 1 https://github.com/sweengineeringlabs/swarch ~/workspace/swarch
  cd ~/workspace/swarch && cargo install --path scm/main/bin --locked
  ```

### Live Action Output (`[doing]`)
- `read_file` → `reading <path>`, `write_file` → `writing <path>`, `edit_file` → `editing <path>`, `list_files` → `listing <path>`
- `git clone ...` → `cloning <repo>`, `git <cmd>` → `executing git <cmd>`
- `gh <cmd>` → `executing gh <cmd>`
- `swartch <args>` → `running swartch <args>`
- `web_search` → `searching web for '<query>'`
- `fetch_url` → `fetching <url>`
- `run_shell` → `running <cmd>`

## 4. Non-Interactive CLI & Benchmarks

```bash
# Single backend bench
python3 scm/scripts/inference_engine.py --bench --bench-backends native_rust --report display

# Full 3-way bench with display + json + html reports
python3 scm/scripts/inference_engine.py --bench --suite tool_call --bench-backends all --llama-cpp-url http://127.0.0.1:8081/v1/chat/completions --report all

# Direct single-backend prompt
python3 scm/scripts/inference_engine.py --suite tool_call --backend native_rust --workdir ~/agentic_workspace/default -p "Read test.py and check git status"

# Automated 3-way + dialogue benchmark harness
python3 scm/scripts/benches/three_way_backend_bench.py --out /tmp/bench_3way_result.json

# FFI C-ABI benchmark
python3 scm/scripts/benches/ffi_bench.py --count 10 --prompt "Hello" --json
```
