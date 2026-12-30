# `microinfer` `v0.5.45` Verification Benchmark Report

- **Date:** `2026-12-30`
- **Commit / Tag:** `v0.5.45` (`llmodel v0.29.36`, `transformer v0.5.33`, `llmtensor v0.28.27`, `math2lm v0.10.16`, `justembed v0.2.23`, `workload-engine v0.28.10`, `gguf v0.2.9`)
- **Host:** `vm540eatz` (`102.209.119.173`, Intel Xeon Gold 6330, 12 vCPUs)

## 1. `inf bench` Load Test

### `qwen3.5-2b-en-q8_0.gguf` (vs `v0.5.25` baseline)

| Metric | `v0.5.25` (`2026-12-29`) | `v0.5.45` (`2026-12-30`) | Delta |
|---|---:|---:|---:|
| `total` requests | `124` | `124` | — |
| `failed` | `0` | `0` | — |
| `best_concurrency` | `8` | `8` | — |
| `peak_rps` | `22,549.8` | **`25,663.3`** | **`+13.8%`** |
| `p99_ms` | `9.8` | **`6.5`** | **`-33.7%`** |

### `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf` (`v0.5.45`)

| Metric | Value |
|---|---:|
| `total` requests | `124` |
| `failed` | `0` |
| `best_concurrency` | `8` |
| `peak_rps` | **`21,557.4`** |
| `p99_ms` | **`11.0`** |

## 2. Live Inference & `WorkloadEngine` Telemetry (`v0.5.45`)

- **`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf`:**
  - Turn 1 (`"hi"`, `prompt_tokens=1`, `completion_tokens=9`): **`1.53 s`** (`5.89 tok/s`)
  - Turn 2 (`"how you doing?"`, `prompt_tokens=14`, `completion_tokens=30`): **`3.80 s`** (`7.90 tok/s`)
  - Total wall-clock: **`5.33 s`** · `total_calls`: `21,176` · `effective_cores`: `9.47 / 12` (`78.9%`) · `waste`: `0`
- **`qwen4-35b-a3b-q4_k_m.gguf`:**
  - Turn 1 (`"hi"`, `prompt_tokens=1`, `completion_tokens=32`): **`7.96 s`** (`4.02 tok/s`)
  - Turn 2 (`"Explain mmap in two sentences."`, `prompt_tokens=7`, `completion_tokens=64`): **`14.87 s`** (`4.30 tok/s`)
