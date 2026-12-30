# Zero-Copy Single-Source-of-Truth GGUF Inference on CPU via Storage-Backed `mmap` and Cost-Calibrated Dispatch

- **Status:** Draft (Ideation)
- **Date:** 2026-12-31
- **Related ADR & Issues:** `transformer/docs/3-design/adr/0001-no-runtime-weight-repacking.md`, `sweengineeringlabs/transformer#25`, `sweengineeringlabs/microinfer#16`, `sweengineeringlabs/math2lm#40`, `sweengineeringlabs/llmquant#18`
- **Verification Report:** `microinfer/docs/5-testing/reports/perf_single_copy_mmap_2026-12-31.md`

---

## Abstract

CPU LLM inference engines commonly repack row-major quantized weights (`Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q6_K`) at load time into 4-column or 8-column interleaved layouts (`Interleaved4x` / `Interleaved8x`) to reduce strided cache-line accesses during multi-row SIMD GEMM/GEMV. While effective for compute-bound prefill, load-time repacking allocates a second heap copy of immutable weights alongside the `mmap`-backed GGUF file, doubling memory footprint, increasing startup latency, and causing OOM failures on 80 GB+ models on 128 GB hosts.

We present empirical evidence from `microinfer` (`workload-engine` + `math2lm` + `llmtensor` + `transformer`) showing that executing zero-allocation SIMD kernels directly against `storage`-backed `mmap` GGUF pages eliminates the duplicate heap allocation (**50.5 GB -> 3.9 GB RSS**, **6.75 s -> 1.07 s load** on a 25.2 GB `30B-A3B` model), enables serving an **81 GB `120B-A12B` MoE model** on a 128 GB host without OOM, and retains **~91.6% of repacked decode throughput** (`8.89` vs `9.71 tok/s`) on `30B-A3B`.

---

## 1. Problem Statement

Standard GGUF stores quantized weight matrices row-by-row. To compute 4 or 8 output rows simultaneously in SIMD registers, CPU runtimes (`llama.cpp`, BLAS-style packers) often repack weights at load time into interleaved blocks. However:

1. **Duplicate Memory & Non-Evictable RSS:** The original GGUF file remains `mmap`-backed (file-backed page cache), while the repacked copy is allocated as anonymous heap `Vec<u8>` (non-evictable without swap).
2. **Load-Time Latency:** Walking and transforming tens of gigabytes of weights delays server readiness by 6x+.
3. **Architectural Coupling:** Layout preferences (`4x` vs `8x`, alignment checks) leak across tensor, layer, and runtime boundaries instead of keeping `storage` (`mmap`/`tmpfs`) as the single source of truth.

---

## 2. Initial Empirical Observations (`vm540eatz`, 128 GB RAM)

Measured with `microinfer` (`inf serve`) on `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf` (25.2 GB) and `nemotron-3-super-120b` (81 GB):

### 2.1 `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf` (Warmup + `max_tokens=64`, `temperature=0`)

| Configuration | Load Time | RSS After Load | Generation Throughput |
| :--- | :--- | :--- | :--- |
| Load-time repacking (`repack=true`) | `6,747 ms` (`6.75 s`) | `50,552 MB` (`50.5 GB`) | `9.71 tok/s` (`64 tok` in `6,590 ms`) |
| Single-copy `mmap` (`--no-repack`) | `1,070 ms` (`1.07 s`) | `3,892 MB` (`3.9 GB`) | `8.89 tok/s` (`58 tok` in `6,522 ms`) |

- **Load speedup:** `6.3x` faster (`6.75 s -> 1.07 s`)
- **RSS reduction:** `-46.7 GB` (`13x` smaller initial RSS)
- **Decode delta:** `-0.82 tok/s` (`~8.4%`)

### 2.2 `nemotron-3-super-120b` (81 GB GGUF)

- **With repacking:** OOMs during load (`~81 GB mmap + ~81 GB repacked heap > 128 GB`).
- **Single-copy `mmap` (`--no-repack`):** Loads in `~12 s` and completes chat requests (`HTTP 200`, `14 tok` in `63.1 s` cold first request).

### 2.3 `inf v0.5.55` Direct-GGUF 4-Row SIMD Verification (`vm540eatz`, 16-tok warmup, `max_tokens=64`, `temperature=0`)

After removing runtime repacking (`transformer#25`, `transformer#26`) and deploying direct-GGUF 4-row SIMD kernels (`math2lm#40`, `math2lm#42`), single-copy `mmap` (`inf v0.5.55`) improved across all three tested models compared to `v0.5.51`:

| Model | File Size | `READY_MS` | `RSS_MB` | `v0.5.51` | `v0.5.55` | Delta |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M` | 25.2 GB | `1,598 ms` | `3,818 MB` | `5.68 tok/s` | **`8.24 tok/s`** (`63 tok` in `7,648 ms`) | **+45.1%** |
| `nemotron-3-nano-30b-a3b-rust-pruned-q8_0` | 33.2 GB | `1,598 ms` | `4,136 MB` | `4.97 tok/s` | **`7.99 tok/s`** (`64 tok` in `8,006 ms`) | **+60.8%** |
| `qwen4-35b-a3b-q4_k_m` | 64.5 GB | `15,203 ms` | `14,274 MB` | `3.24 tok/s` | **`3.60 tok/s`** (`64 tok` in `17,786 ms`) | **+11.1%** |

### 2.4 Empirical Evidence for H1: AVX-512F vs AVX2 `dot_q8_row_4x` (`math2lm#41`)

Widening `dot_q8_row_4x` from 256-bit AVX2 to 512-bit AVX-512F on 12 Xeon cores did not improve end-to-end `M = 1` decode throughput:
- **`inf v0.5.52` (AVX2 `dot_q8_row_4x`):** `58 tok` in `7,032 ms` (**`8.25 tok/s`**), LM head `Gemv` `9.15 ms/call`.
- **`inf v0.5.53` (AVX-512F `dot_q8_row_4x`):** `63 tok` in `7,968 ms` (**`7.91 tok/s`**), LM head `Gemv` `8.85 ms/call`, `alloc=0`, `util=93.8%`.

Because compute width doubled while `alloc=0` and `util=93.8%`, this confirms **H1**: `M = 1` decode is DRAM memory-bandwidth bound rather than ALU-bound.

---

## 3. End-to-End Pipeline: `llmquant` + `storage` (`mmap`) + `math2lm`

The reason runtime weight duplication is unnecessary in this stack is the division of responsibilities across quantization, storage, and compute:

1. **Compact Standard GGUF as Single Source of Truth (`llmquant`):** `llmquant` writes **standard row-major GGUF blocks** (`Q4_K`, `Q5_0`, `Q6_K`, `Q8_0`), not an interleaved repacked format. Quantization decisions are resolved offline once when producing the GGUF artifact, including `--no-preserve-output` (`quant_cli_gateway.rs:22`) for quantizing `output.weight` / `lm_head`.
2. **Zero-Copy Page-Cache Mapping (`workload-engine` `storage`):** `storage` maps the GGUF file via `mmap` once with zero heap weight copies (`3,818 MB` RSS on a 25.2 GB `30B-A3B` model; `4,136 MB` RSS on a 33.2 GB `Q8_0` model; no OOM on an 81 GB `120B` model on a 128 GB host).
3. **Direct-GGUF 4-Row SIMD Kernels (`math2lm` + `workload-engine`):** `math2lm` executes 4-row SIMD / AVX-512 VNNI kernels directly over the mapped row-major GGUF blocks (`8.24 tok/s` on `30B-A3B` `Q4_K_M`, `7.99 tok/s` on `Q8_0`).
4. **Raising the Decode Ceiling via `llmquant` Precision Policy (`llmquant#18`):** Because `M = 1` decode is DRAM-bandwidth bound (`math2lm#41`), decode throughput scales inversely with bytes streamed from DRAM per token. Tightening `llmquant` quantization policy on `output.weight` / `Q8_0` layers (`llmquant#18`) directly reduces per-token DRAM traffic and raises the hardware decode ceiling without any runtime repacking or memory duplication.

---

## 4. Research Questions & Hypotheses

1. **H1 (Memory-Bandwidth Bound Decode):** For `M = 1` decode on sparse MoE models (`30B-A3B`, `120B-A12B`), DRAM bandwidth—not L1/L2 prefetcher stream count—is the dominant bottleneck, so direct GGUF-layout SIMD kernels with cost-calibrated `workload-engine` dispatch can match or beat repacked decode without any heap weight copy.
2. **H2 (Prefill `M > 1` Characterization):** Quantify the exact prefill crossover (`M = 16, 64, 256, 512`) between repacked vs direct GGUF-layout kernels and determine whether tiled `M`-blocking in `math2lm` closes any prefill gap without weight duplication.
3. **H3 (OS Page-Cache vs Anonymous RSS Behavior):** Measure steady-state RSS, major/minor page faults, and multi-model co-residency under memory pressure when weights remain 100% file-backed via `storage` (`mmap` / `tmpfs`).
4. **H4 (Direct Comparison Against `llama.cpp` / `ollama`):** Benchmark `inf` (single-copy `mmap`, no repack) vs `llama.cpp` (default vs `--no-mmap` / repack) across `30B-A3B`, `Qwen4-35B-A3B`, and `120B-A12B` on load time, RSS, prefill `tok/s`, and decode `tok/s`.

---

## 5. Planned Experimental Methodology

- **Hardware:** `vm540eatz` (128 GB RAM, bare-metal Linux).
- **Models:** `Nemotron-3.5-Lightning-30B-A3B` (`Q4_K_M`), `Qwen4-35B-A3B` (`Q4_K_M`), `Nemotron-3-Super-120B` (`Q4_K`/`Q5_0`).
- **Metrics:** Cold/warm load time, `/proc/<pid>/status` `VmRSS` / `RssFile` / `RssAnon`, prefill `tok/s` (`pp128`, `pp512`), decode `tok/s` (`tg64`, `tg128`), and `perf stat` LLC-load-misses / DRAM bandwidth utilization.
