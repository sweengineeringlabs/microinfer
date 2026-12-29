# 3-Way Backend & Dialogue Benchmark Report

- **Timestamp:** `2026-12-27`
- **Host:** `vm540eatz` (`archcode@102.209.119.173`)
- **Harness:** `scm/scripts/benches/three_way_backend_bench.py` (`scm/scripts/inference_engine.py --suite tool_call -p "hi" -p "how you doing?"`, plus `@Architect hi` / `@Reviewer hi` dialogue)
- **Versions:** `microinfer` `refactor/issue-9-landscape-migration` (`0c60fd6`), `llmodel` `v0.28.1` (`0970a66`), `transformer` `v0.5.4` (`09cc03d`), `llmtensor` `v0.27.2`, `math2lm` `v0.9.0`, `workload-engine` `v0.28.0`, `gguf` `v0.1.0`

## 1. `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf` (Same Model Across All 3)

| Backend | Exit Code | Turn 1 (`"hi"`) | Turn 2 (`"how you doing?"`) | Total Wall-Clock | vs `native_rust` |
|---|---:|---:|---:|---:|---:|
| `native_rust` (`inf serve` `:8080`) | `0` | **21.6s** | **5.3s** | **27.12s** | `1.00x` |
| `llama_cpp` (`llama-server` `:8081`) | `0` | 34.5s | 8.7s | 43.45s | `1.60x` slower |
| `ollama` (`:11434`, warm) | `0` | 36.9s | 7.2s | 44.25s | `1.63x` slower |

### `native_rust` `WorkloadEngine` Telemetry (`GET /v1/bench`)
- **`total_calls`:** `19,490`
- **`total_ms`:** `24,063.98 ms` (`27,125.32 ms` wall time)
- **`effective_cores`:** `10.31` (`85.9%` core utilization), **`total_waste_events`:** `0`
- **Top 8 ops:** `MoeExperts` (`7,144.2 ms`, `63` calls, `97.8%`), `Gemm` (`4,961.1 ms`, `4,617` calls, `92.1%`), `Gemm` (`3,982.8 ms`, `1,311` calls, `82.8%`), `matmul_rows` (`1,919.3 ms`, `23` calls, `93.6%`), `MoeExperts` (`1,705.0 ms`, `2,530` calls, `81.5%`), `AttentionSeqFirst` (`1,464.6 ms`, `6` calls, `90.9%`), `Mamba2Scan` (`712.3 ms`, `1,311` calls, `82.0%`), `Mamba2Conv1d` (`421.9 ms`, `46` calls, `89.6%` — down from `1,356` calls after `transformer v0.5.4` inline decode).
- **Dialogue (`native_rust`):** `@Architect` `33.47s`, `@Reviewer` `22.67s`.

## 2. `qwen3.5-2b-en-q8_0.gguf` (`native_rust` vs `ollama`)

| Backend | Exit Code | Turn 1 (`"hi"`) | Turn 2 (`"how you doing?"`) | Total Wall-Clock | vs `native_rust` |
|---|---:|---:|---:|---:|---:|
| `native_rust` (`inf serve` `:8080`) | `0` | **13.1s** | **3.1s** | **16.45s** | `1.00x` |
| `ollama` (`:11434`, warm) | `0` | 16.3s | 4.4s | 20.84s | `1.27x` slower |

- Fixed `completion_tokens: 0` / `(empty response from model)` in `Generator`'s `<|im_start|>` template handling (`assistant\n<think>\n\n</think>\n\n` prefix when `<think>`/`</think>` is present in the model template), bringing `native_rust` from `25.37s` (empty) to **`16.45s`** (valid replies on both turns, `18,288` calls, `8.79` effective cores / `73.2%`, `0` waste events).
