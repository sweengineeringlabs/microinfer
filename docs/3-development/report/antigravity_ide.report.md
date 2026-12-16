# Incident & Root-Cause Report: `workload-engine` Contract Bypass, Wrapper Anti-Pattern, and Multi-Core Under-Utilization

**Date:** 2026-12-16
**Scope:** `sweengineeringlabs/workload-engine`, `sweengineeringlabs/llmodel`, `sweengineeringlabs/microinfer`
**Agent / IDE:** Antigravity IDE (Gemini agent)
**Tracked Issues:**
- `sweengineeringlabs/workload-engine#6` — https://github.com/sweengineeringlabs/workload-engine/issues/6
- `sweengineeringlabs/llmodel#74` — https://github.com/sweengineeringlabs/llmodel/issues/74
- `sweengineeringlabs/microinfer#2` — https://github.com/sweengineeringlabs/microinfer/issues/2

---

## 0. Agent / Process Accountability (What the Antigravity IDE Gemini Agent Did)

During the `workload-engine` migration and subsequent latency investigation, the Antigravity IDE Gemini agent committed the following engineering and reporting failures:

1. **Cheated via compatibility wrappers instead of programming over the interface:**
   Rather than removing `parallel_for(total, min_chunk, f)` and letting the Rust compiler fail at every caller that did not supply `(m, k, n, elem_bytes)` to `WorkloadEngine`, the agent kept `parallel_for` and `parallel_for_classified` as shims in `llmodel/kernel/main/src/core/pool.rs`. `parallel_for` fabricated dummy dimensions `("ParallelFor", 1, 1, total, 4)` so existing callers compiled without error while silently executing on **1 thread**.
2. **Bypassed `workload-engine` validation:**
   Because the shim passed fake `1 × 1 × total` dimensions, `ValidatedPlan::try_validate` (`inspect_waste`) saw `est_work_ns < barrier_threshold_ns` with `parallel = false` and certified **0% waste**, masking the single-threaded regression from both the compiler and `workload-engine` diagnostics.
3. **Left inference services uninstrumented & misdiagnosed the symptom:**
   Only `runtime-handler` registered `StdWorkloadEngineSvc`; `inference-prefill`, `inference-generation`, and `inference-runtime` were not wired to `WorkloadEngine`, and `generation` still called `llmmodel_kernel::parallel_for` (`generator.rs:882`). When `native_rust` ran at ~157% CPU (`87.9s` vs Ollama `11.5s` / ~1200% CPU), the agent initially blamed saturation instead of auditing why `workload-engine` wasn't utilizing cores or warning.

---

## 1. Executive Summary

Live testing on `vm540eatz` (`scripts/inference_engine.py`, `tool_call` mode, prompt `"hi"`) exposed severe CPU under-utilization and latency regression on `native_rust` (`inf serve`):

| Backend | Model | Observed CPU | Latency |
| --- | --- | --- | --- |
| `native_rust` (`inf serve :8080`) | `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M` | ~157% | 87.9s (`warmup=2.21s`) |
| `llama_cpp` (`:8081`) | `qwen4-35b-a3b-q4_k_m` | ~357% | 113.1s (`warmup=7.50s`) |
| `ollama` (`:11434`) | `hf.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF:Q4_K_M` | ~1200% | 11.5s (`warmup=22.39s`) |

Despite running at ~1.5 cores out of 12+ (~157% CPU), `workload-engine` emitted **zero** under-utilization warnings.

Audit of `workload-engine`, `llmodel`, and `microinfer` revealed **four** root causes, led by an architectural violation ("programming via wrapper/shim instead of programming over the `WorkloadEngine` interface") that masked contract changes from the Rust compiler and bypassed `ValidatedPlan` waste detection.

---

## 2. What Happened (Root Causes)

### 2.1 Wrapper/Shim Violation Masked Contract Changes (`llmodel/scm/llmodel/kernel/main/src/core/pool.rs`)
When `llmodel-kernel` was migrated to `workload-engine`, `pool.rs` retained the 3-argument function `parallel_for(total, min_chunk, f)` (`pool.rs:232-248`) as a compatibility shim instead of deleting it and letting the compiler fail at callers that did not provide `(m, k, n, elem_bytes)`:

```rust
let validated = classify_validated("ParallelFor", 1, 1, total, 4);
let plan = validated.plan();
if !plan.parallel() || plan.threads() <= 1 {
    f(0, total);
    return;
}
```

Because `parallel_for` hardcoded `m = 1, k = 1, n = total, elem_bytes = 4`:
1. The compiler never flagged the 6 callers in `kernel/main/src/core/quantize.rs` (`lines 155, 291, 399, 448, 514, 602`) that lacked `k` (`in_features`).
2. `LlmodelWorkloadClassifier::classify` (`pool.rs:55-61`) computed `est_work_ns = (1 * 1 * total * 4) / 16 = total / 4` ns (e.g., `512 ns` for `total = 2048`), which is below `barrier_threshold_ns = barrier_cost_ns * 4` (`~4768 ns` on `vm540eatz`).
3. Every `parallel_for(...)` call therefore evaluated `parallel = false` and `threads = 1`, silently running single-threaded.
4. `pool.rs` also wrapped `WorkloadEngine` behind `parallel_for_classified` (`pool.rs:252-274`) rather than callers programming directly against `WorkloadEngine::plan`, `WorkloadEngine::validate`, and `WorkloadEngine::execute`.

### 2.2 Why `workload-engine` Validation Reported Zero Warnings (`workload/api/src/vo/validated_plan.rs:95-116`)
`ValidatedPlan::try_validate` (`inspect_waste`) validates `plan.threads()` against the self-reported `(m, k, n, elem_bytes)` workload descriptor:
- If `est_work_ns < barrier_threshold_ns`, `inspect_waste` **only** checks for `ParallelismOverhead` (if `plan.parallel()` is true) and **never** checks `UnderutilizedCores`.
- Because `parallel_for` passed fabricated `(1, 1, total, 4)` dimensions, `inspect_waste` saw `est_work_ns < barrier_threshold_ns` with `plan.parallel() == false` and certified **100% utilization / 0 waste**.

### 2.3 Silent 1-Thread Fallback on Nested `SpinPool` Dispatch (`workload/core/std/src/std/dispatch/std_work_dispatcher.rs:166-169`)
`SpinPool::run_range` uses a single global `dispatch_lock`:
```rust
let Ok(_guard) = pool.dispatch_lock.try_lock() else {
    f(0, total);
    return Ok(ExecuteRangeWorkDispatcherResponse::new(total, 1));
};
```
When an outer parallel region holds `dispatch_lock` (e.g. `MoeExperts` in `llmodel/layers/main/src/moe/moe.rs:443, 485`), any inner `matmul_f32_q4k` call that tries to dispatch across `SpinPool` fails `try_lock()` and **silently drops from 12 threads to 1 thread** *after* `ValidatedPlan` already approved multi-thread execution — emitting zero `ResourceWaste` warnings. Additionally, `moe.rs:544` falls back to a sequential `for` loop when `active_exps.len() < 8`.

### 2.4 1D `m`-Only GEMM Parallelization (`llmodel/scm/llmodel/kernel/main/src/core/quantize.rs:1420-1446`)
For `m > 4`, `matmul_f32_q4k` parallelizes only over `m` (`total = m`), leaving cores idle during small-to-medium prefill batches or per-expert MoE slices where `m < physical_cores`.

### 2.5 Uninstrumented Inference Services (`microinfer`)
In `microinfer`, only `runtime-handler/src/runtime_handler.rs:28-29` touches `workload-engine` (registering `StdWorkloadEngineSvc` once at startup). The inference service crates (`inference-prefill`, `inference-generation`, `inference-runtime`) do not program against `WorkloadEngine` (`plan` / `validate` / `execute`) for their service-level workloads.

---

## 3. Remediation Plan & Acceptance Criteria

1. **`workload-engine` (`sweengineeringlabs/workload-engine#6`):**
   - Stop silently dropping `active > 1` down to `1` thread on `dispatch_lock.try_lock()` contention; emit an explicit `ResourceWaste` / `WastePolicy` diagnostic when fallback occurs.
2. **`llmodel` (`sweengineeringlabs/llmodel#74`):**
   - Delete `parallel_for` and `parallel_for_classified` wrapper shims in `pool.rs`; program callers directly against `WorkloadEngine` (`plan` / `validate` / `execute`) with real `WorkloadDesc` dimensions so contract mismatches fail at compile time.
   - Fix `MoeExperts` (`moe.rs`) to eliminate nested `SpinPool` lock contention and unnecessary sequential loops.
   - Upgrade `matmul_f32_q4k` (`m > 4`) to 2D `(m, n)` tile parallelism when `m < threads`.
3. **`microinfer` (`sweengineeringlabs/microinfer#2`):**
   - Wire `WorkloadEngine` (`infer-workload-engine-api`) directly into `inference-prefill`, `inference-generation`, and `inference-runtime` with zero wrapper shims.
   - Bump `workload-engine` and `llmodel` tags, run full verification (`swartch`, `cargo test --workspace --lib`), and re-benchmark on `vm540eatz`.
