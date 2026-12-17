# 3-Way Backend & Dialogue Benchmark Report

- **Timestamp:** `2026-12-17T13:05:07Z` (`2026-12-17T15:05:07+02:00`)
- **Host:** `vm540eatz` (`archcode@102.209.119.173`)
- **Harness:** `scm/scripts/benches/three_way_backend_bench.py` (`scm/scripts/inference_engine.py --suite tool_call -p "hi" -p "how you doing?"`, plus `team` dialogue `_agent_worker` individual-agent routing)
- **Versions:** `microinfer` `dev` (`d7ed49c` / `v0.2.0`), `llmodel` `v0.20.21` (`59d6c6d`)

## 1. 3-Way Multi-Turn `tool_call` Benchmark

Prompts:
1. Turn 1: `"hi"`
2. Turn 2: `"how you doing?"`

| Backend | Model | Endpoint | Turn 1 (`"hi"`) | Turn 2 (`"how you doing?"`) | Total Wall-Clock |
|---|---|---|---:|---:|---:|
| `native_rust` | `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M` | `http://127.0.0.1:8080/v1/chat/completions` | **15.0s** | **2.9s** | **18.16s** |
| `ollama` | `hf.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF:Q4_K_M` | `http://127.0.0.1:11434/v1/chat/completions` | 35.9s | 4.8s | 40.89s |
| `llama_cpp` | `qwen4-35b-a3b-q4_k_m` | `http://127.0.0.1:8081/v1/chat/completions` | 229.6s | 109.7s | 339.49s |

> Note: On Turn 1, Ollama incurred cold model-load latency (`35.9s` vs `11.6s` when already warm). On Turn 2 (cached state), `native_rust` completed in **2.9s** vs Ollama **4.8s** and `llama_cpp` **109.7s**.

### Transcripts

**`native_rust` (`rc=0`, `18.16s`):**
- `you> hi` -> `agent> Hello! How can I help you today?` `[15.0s]`
- `you> how you doing?` -> `agent> I'm doing well, thank you for asking! As an AI, I'm always ready to help with questions, tasks, or just chat. How are you doing today?` `[2.9s]`

**`ollama` (`rc=0`, `40.89s`):**
- `you> hi` -> `agent> Hello! How can I help you today?` `[35.9s]`
- `you> how you doing?` -> `agent> I'm doing well, thank you for asking! As an AI, I'm always ready to help with questions, tasks, or just chat. How are you doing today?` `[4.8s]`

**`llama_cpp` (`rc=0`, `339.49s`):**
- `you> hi` -> `[229.6s]` (with `<think>...</think>` + tool capability summary)
- `you> how you doing?` -> `[109.7s]` (with `<think>...</think>` + conversational reply)

## 2. `native_rust` `WorkloadEngine` Breakdown (`GET /v1/bench`)

Collected across the 2-turn `native_rust` run (`POST /v1/bench/reset` prior to run):

- **`total_calls`:** `12,915`
- **`total_ms`:** `14,829.59 ms` (`14.83s` of `18.16s` total wall-clock)
- **`total_waste_events`:** `0`

Top 8 buckets:

| Op | `bandwidth_bound` | Calls | `avg_workers` | `total_ms` |
|---|---|---:|---:|---:|
| `matmul_q8_repacked_8x_batched_experts` | `false` | 92 | 12.0 | 7,413.84 ms |
| `matmul_q8_repacked_8x_rows` | `false` | 208 | 12.0 | 3,557.60 ms |
| `matmul_q8_repacked_8x_rows` | `true` | 4,622 | 12.0 | 1,291.06 ms |
| `matmul_q8_repacked_8x_multi_expert` | `true` | 2,024 | 12.0 | 1,091.69 ms |
| `mamba2_scan_prefill` | `false` | 46 | 12.0 | 350.02 ms |
| `llmtensor_gqa_flash_attn` | `false` | 12 | 12.0 | 330.50 ms |
| `mamba2_conv1d` | `true` | 46 | 12.0 | 212.54 ms |
| `mamba2_scan_decode` | `true` | 1,012 | 12.0 | 96.85 ms |

## 3. Team Dialogue Individual-Agent Test

Executed via `scm/scripts/benches/three_way_backend_bench.py` (`_parse_admin_target`, `_team_system_prompt`, `_agent_worker`, `_extract_peer_handoff`) with both agents configured on `native_rust` (`:8080`, `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M`, `tool_policy="read_only"`):

| Admin Input | Parsed Target | Body | Latency | Reply | Peer Handoff |
|---|---|---|---:|---|---|
| `@Architect hi` | `A` | `hi` | **13.50s** | `"Hello! How can I help you today?"` | `null` |
| `@Reviewer hi` | `B` | `hi` | **11.79s** | `"hi there! How can I help you today?"` | `null` |

## 4. Local Verification (`d7ed49c`)

- **`cargo test --manifest-path scm/main/Cargo.toml --workspace -j 2`:** Passed (`0` failures across all 18 crates; HF `content_correctness` test `#[ignore]` without `LLMINFERENCE_CC_HF_ID`).
- **`swartch.exe` (`vocabulary.toml`):** `37` offences across `18` packages (`24x PACKAGE_ERR_018`, `8x LIB_ERR_002`/`SPI_ERR_002`, `4x CORE_ERR_001`/`CORE_ERR_003`, `1x FLOW_ERR_001`; `0` theme/builder/test offences).
