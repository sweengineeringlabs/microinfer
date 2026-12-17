# 3-Way Backend & Dialogue Benchmark Report

- **Timestamp:** `2026-12-17T05:02:48Z` (`2026-12-17T07:02:48+02:00`)
- **Host:** `vm540eatz` (`archcode@102.209.119.173`)
- **Harness:** `scripts/inference_engine.py` (`--suite tool_call`, `-p "hi" -p "how you doing?"`, plus `team` dialogue `_agent_worker` individual-agent routing)
- **Versions:** `microinfer` `dev` (`f72f16f` / `v0.2.0`), `llmodel` `v0.20.21` (`59d6c6d`)

## 1. 3-Way Multi-Turn `tool_call` Benchmark

Prompts:
1. Turn 1: `"hi"`
2. Turn 2: `"how you doing?"`

| Backend | Model | Endpoint | Turn 1 (`"hi"`) | Turn 2 (`"how you doing?"`) | Total Wall-Clock |
|---|---|---|---:|---:|---:|
| `native_rust` | `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M` | `http://127.0.0.1:8080/v1/chat/completions` | **17.2s** | **2.5s** | **19.79s** |
| `ollama` | `hf.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF:Q4_K_M` | `http://127.0.0.1:11434/v1/chat/completions` | 32.2s | 4.6s | 37.07s |
| `llama_cpp` | `qwen4-35b-a3b-q4_k_m` | `http://127.0.0.1:8081/v1/chat/completions` | 223.7s | 112.8s | 336.64s |

> Note: On Turn 1 in this run, Ollama incurred cold/model-reload latency (`32.2s` vs `11.6s` when already warm in memory). On Turn 2 (cached state), `native_rust` completed in **2.5s** vs Ollama **4.6s** and `llama_cpp` **112.8s**.

### Transcripts

**`native_rust` (`rc=0`, `19.79s`):**
- `you> hi` -> `agent> Hi there! How can I help you today?` `[17.2s]`
- `you> how you doing?` -> `agent> I'm doing well, thank you for asking! I'm ready to help you with any questions or tasks you have. How are you doing today?` `[2.5s]`

**`ollama` (`rc=0`, `37.07s`):**
- `you> hi` -> `agent> Hello! How can I help you today?` `[32.2s]`
- `you> how you doing?` -> `agent> I'm doing well, thank you for asking! As an AI, I'm always ready and happy to help with any questions or tasks you have. How are you doing today? Is there anything specific I can assist you with?` `[4.6s]`

**`llama_cpp` (`rc=0`, `336.64s`):**
- `you> hi` -> `[223.7s]` (with `<think>...</think>` + tool capability summary)
- `you> how you doing?` -> `[112.8s]` (with `<think>...</think>` + conversational reply)

## 2. `native_rust` `WorkloadEngine` Breakdown (`GET /v1/bench`)

Collected across the 2-turn `native_rust` run (`POST /v1/bench/reset` prior to run):

- **`total_calls`:** `11,843`
- **`total_ms`:** `16,498.54 ms` (`16.50s` of `19.79s` total wall-clock)
- **`total_waste_events`:** `0`

Top 8 buckets:

| Op | `bandwidth_bound` | Calls | `avg_workers` | `total_ms` |
|---|---|---:|---:|---:|
| `matmul_q8_repacked_8x_batched_experts` | `false` | 92 | 12.0 | 8,737.93 ms |
| `matmul_q8_repacked_8x_rows` | `false` | 208 | 12.0 | 3,736.10 ms |
| `matmul_q8_repacked_8x_rows` | `true` | 4,202 | 12.0 | 1,133.38 ms |
| `matmul_q8_repacked_8x_multi_expert` | `true` | 1,840 | 12.0 | 1,002.14 ms |
| `mamba2_scan_prefill` | `false` | 46 | 12.0 | 367.83 ms |
| `llmtensor_gqa_flash_attn` | `false` | 12 | 12.0 | 352.55 ms |
| `llmtensor_rms_norm_inplace` | `true` | 104 | 12.0 | 292.85 ms |
| `llmtensor_matmul` | `false` | 46 | 12.0 | 263.50 ms |

## 3. Team Dialogue Individual-Agent Test

Executed via `scripts/inference_engine.py` (`_parse_admin_target`, `_team_system_prompt`, `_agent_worker`, `_extract_peer_handoff`) with both agents configured on `native_rust` (`:8080`, `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M`, `tool_policy="read_only"`):

| Admin Input | Parsed Target | Body | Latency | Reply | Peer Handoff |
|---|---|---|---:|---|---|
| `@Architect hi` | `A` | `hi` | **12.27s** | `"Hello! How can I help you today?"` | `null` |
| `@Reviewer hi` | `B` | `hi` | **11.05s** | `"Hi there! How can I help you today?"` | `null` |

Both individual-agent `@<Role>` greetings routed cleanly to the targeted side only (`A` / `B`) with zero unintended peer handoffs.
