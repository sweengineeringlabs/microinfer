# `microinfer` Landscape Migration & Performance Review Report

- **Date:** 2026-12-27
- **Issue:** `sweengineeringlabs/microinfer#9`
- **Target Landscape:** `gguf v0.1.0`, `workload-engine v0.28.0`, `math2lm v0.9.0`, `llmtensor v0.27.2`, `transformer v0.5.3`, `llmodel v0.28.0`

---

## 1. Dependency & `Cargo.lock` Audit

| Finding | Location | Impact |
|---|---|---|
| **Stale `infer-hardware-api` pin (`v0.2.3`)** | `scm/main/runtime/bin/Cargo.toml:55` | Pulls old `workload-engine v0.2.3` alongside `v0.28.0` (`hardware-pattern`, `hardware-os-spi`, `synchronous-workload-*`). |
| **3× duplicate `infer-hardware-api` in `Cargo.lock`** | `Cargo.lock` (`v0.2.0`, `v0.2.3`, `v0.28.0`) | `justembed` (`swe-ml-embedding rev=962f0d7`) pulls `v0.2.0`; `microinfer-bin` + `llmlora v0.1.3` pull `v0.2.3`; `hardware-pattern` pulls `v0.28.0`. |
| **Legacy `llmtensor` (`rev=3f2fb98`) + `faer` in `Cargo.lock`** | `Cargo.lock:2035-2040` via `swe-ml-embedding` | Old monolithic `llmtensor` + `faer` remain in the dependency graph through `runtime/core/axum-spi/Cargo.toml` (`justembed`). |
| **Unused `rayon = "1.8"` (`1.12.0` in `Cargo.lock`)** | `scm/main/thread_config/core/rayon-spi/Cargo.toml` | Compiled and initialized as a 12-thread global pool in `inf_cli.rs:265-268` despite zero Rayon usage in `microinfer` or `llmodel`. |
| **Direct layer-skipping dependencies** | `runtime/bin/Cargo.toml`, `runtime/gateway/ffi/Cargo.toml` | Ingress/bin crates depend directly on `llmtensor-quantization-{api,math2lm-spi}` and `gguf-{api,handler,mmap-spi}` alongside `llmodel-*`. |

---

## 2. Extracted Domain Usage, Duplication & Migration Status

- **`gguf` (`v0.1.0`):** Consumed directly by `mictl` (`gguf_cmd.rs`, `tokenizer_backend.rs`). `tokenizer_backend.rs:39-80` manually extracts `tokenizer.ggml.tokens`, `tokenizer.ggml.scores`, `tokenizer.ggml.token_type`, and `tokenizer.ggml.merges` from raw `GgufValue` maps instead of delegating GGUF-to-`TokenizerSource` conversion to `llmodel`/`gguf`.
- **`workload-engine` (`v0.28.0`):** Consumed via `synchronous-workload-{pattern,std}` and `hardware-{pattern,os-spi}`, but fragmented by legacy `thread_config/core/rayon-spi`, stale `infer-hardware-api v0.2.3`, and `llmlora v0.1.3` (`workload-engine v0.2.3`).
- **`math2lm` (`v0.9.0`) & `llmtensor` (`v0.27.2`):** `microinfer` has zero direct `math2lm` imports, but `runtime/bin` and `runtime/gateway/ffi` still bind directly to `llmtensor-quantization-{api,math2lm-spi}` (`QuantKernelBuilder` / `SpiQuantKernelSvc`), and `axum-spi` pulls legacy `llmtensor` (`rev=3f2fb98`) via `justembed`.
- **`transformer` (`v0.5.3`) & `llmodel` (`v0.28.0`):** `microinfer` properly delegates tensor/layer execution to `llmodel-model-api` (`ModelEngine`), while `generation/core/local-spi` (`Generator`, `SamplingBuffer`) and `runtime/core/axum-spi` (`handler.rs`) own sampling, chat-template rendering, `<tool_call>` XML parsing/constraints, and `PrefixCache` (`SnapshotPrefix` / `RestorePrefix`).

---

## 3. `swartch` Architectural Audit

Running `swartch.exe audit check` against `scm/main/` (using `microagent/scm/configs/vocabulary.toml` because `microinfer` has no `vocabulary.toml` in `scm/`) reported **41 offences across 20 packages**:

| Rule Code | Count | Primary Location |
|---|---:|---|
| `GATEWAY_ERR_002` | 10 | `runtime/gateway/ffi/src/ffi/vo/{ffi_api,llm_handle}.rs` (`Box` / `dyn` type erasure in gateway) |
| `CORE_ERR_008` | 7 | `runtime/gateway/ffi/Cargo.toml` (ingress gateway depends directly on `*-spi` and `*-std` crates) |
| `FLOW_ERR_001` | 5 | `inf_cli.rs`, `mictl_cli.rs`, `ffi_api.rs` (direct `*Svc` calls bypassing handlers) |
| `BIN_ERR_001` | 4 | `inf_cli.rs`, `mictl_cli.rs` (`SpiQuantKernelSvc`, `StdWorkloadExecutorSvc` called directly from `bin`) |
| `AF_ERR_001` / `AF_ERR_003` | 4 | `runtime/gateway/ffi/src/ffi/vo/` (datatypes inside `ingress` package) |
| `TEST_ERR_003` / `TEST_ERR_004` | 4 | `runtime/core/axum-spi/tests/workload_executor_{e2e,int}_test.rs` (missing `_error` / `_edge` tests) |
| `PACKAGE_ERR_020` / `005` / `FORM_ERR_001` | 4 | `runtime/gateway/ffi` layout & module privacy doctests |
| `THEME_ERR_004` / `INGRESS_ERR_002` / `VO_ERR_010` | 3 | `axum-spi/src/spi/spi_workload_executor.rs`, `ffi_api.rs` |

---

## 4. Runtime Overhead & 3-Way Benchmark Findings

1. **Competing Thread Pools (`inf_cli.rs:252-268`):** `inf` starts a multi-thread Tokio runtime, spawns a 12-thread global Rayon pool (`SpiThreadConfig`), and runs `WorkloadEngine`'s `SpinPool`.
2. **Process-Wide `CountingAlloc` (`inf_cli.rs:8`, `counting_alloc.rs:74-115`):** `#[global_allocator]` wraps `std::alloc::System` in `CountingAlloc`, adding atomic `fetch_add` instrumentation to every heap `alloc`/`dealloc`/`realloc` whenever `MICROINFER_BENCH_WORKLOAD` is enabled.
3. **`qwen3.5-2b-en-q8_0.gguf` Regression & Empty Output (`task-6327`):**
   - Direct `llmodel` beats `llama.cpp` (`2.01x` `pp128`, `1.49x` `tg32`), yet via `microinfer` `native_rust` took **`25.37s`** (`16.3s` + `8.9s`), lost to `ollama` (**`17.86s`**), and returned **`(empty response from model)`** on both turns.
   - `GET /v1/bench` recorded **`7.2` effective cores (`60.0%` utilization)** and **`4.83s`** (`25.37s - 20.54s`) outside `WorkloadEngine`.
4. **Nemotron `v0.20.21` -> `v0.28.0` Regression (`task-6355` vs `3_way_backend_bench_2026-12-17T15-05-07.md`):**
   - `native_rust` wall time increased **+46.4%** (`18.16s` -> **`26.59s`**), `WorkloadEngine` time rose **+60.8%** (`14.83s` / `12,915` calls -> **`23.85s`** / `21,442` calls), and `effective_cores` dropped from `12.0` to `10.23` (`85.3%`).
   - `AttentionSeqFirst` jumped from `330.50 ms` (`12` calls) to **`1,482.89 ms`** (`6` calls); `Mamba2Conv1d` jumped from `46` calls (`212.54 ms`) to **`1,356` calls** (`453.77 ms`) because `transformer/scm/main/ssm/core/llmtensor-spi/src/hybrid.rs:252-280` dispatches `seq_len == 1` decode to `WorkloadDispatcher` on every token.
5. **Non-Apples-to-Apples Historical Baseline:** `3_way_backend_bench_2026-12-17T15-05-07.md` compared `native_rust` (Nemotron) against `llama_cpp` (`qwen4-35b-a3b-q4_k_m`, `339.49s`). Same-model Nemotron `llama_cpp` runs in `55.82s` (`2.10x`).

---

## 5. Derived Migration Tasks & Acceptance Criteria

The following concrete tasks are derived from this review for Phase 2 of `microinfer#9`:
1. Remove `thread_config/core/rayon-spi` (`rayon`) and `ThreadConfigHandler::apply` from `inf_cli.rs` / workspace `Cargo.toml`.
2. Remove `CountingAlloc` from default `inf` `#[global_allocator]` (or gate behind an opt-in Cargo feature).
3. Remove `infer-hardware-api v0.2.3` from `runtime/bin/Cargo.toml`, decouple/upgrade `justembed` (`swe-ml-embedding`) and `llmlora` (or isolate behind features) so legacy `llmtensor rev=3f2fb98` + `faer` + `infer-hardware-api v0.2.0/v0.2.3` are eliminated from `Cargo.lock`.
4. Route `runtime/bin` and `runtime/gateway/ffi` through handlers (`*Handler`) rather than direct `SpiQuantKernelSvc` / `StdWorkloadExecutorSvc` / `llmtensor-quantization-*` calls, and add `vocabulary.toml` for `microinfer` `swartch` CI.
5. Fix `qwen3.5-2b-en-q8_0.gguf` `(empty response from model)` in `tool_call` mode, eliminate the `4.83s` non-`WorkloadEngine` overhead, and fix `Mamba2Conv1d` inline `seq_len == 1` decode + `AttentionSeqFirst` regression.
6. Re-run apples-to-apples `three_way_backend_bench.py` on both `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf` and `qwen3.5-2b-en-q8_0.gguf` with allocator tracking disabled.
