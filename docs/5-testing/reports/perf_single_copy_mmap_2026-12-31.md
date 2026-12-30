# Single-Copy `mmap` GGUF & Direct SIMD Optimization Report

- **Date:** 2026-12-31
- **Host:** `vm540eatz` (Intel Xeon Gold 6330 @ 2.00 GHz, 12 vCPUs, AVX-512F/VL/VNNI, 128 GB RAM)
- **Versions:** `microinfer v0.5.55`, `llmodel v0.29.46`, `transformer v0.5.42`, `llmtensor v0.28.32`, `math2lm v0.10.19`
- **Related ADR & Issues:**
  - ADR: `transformer/docs/3-design/adr/0001-no-runtime-weight-repacking.md`
  - Research Draft: `microinfer/docs/0-ideation/papers/single-copy-mmap-gguf-cpu-inference.md`
  - Issues: `sweengineeringlabs/transformer#25` (closed), `sweengineeringlabs/transformer#26` (closed), `sweengineeringlabs/math2lm#40` (open), `sweengineeringlabs/math2lm#41` (closed), `sweengineeringlabs/math2lm#42` (closed), `sweengineeringlabs/microinfer#16` (open), `sweengineeringlabs/llmquant#18` (open)

---

## 1. Summary of Changes

1. **Latent MoE Support (`transformer v0.5.35`, `llmodel v0.29.40`):**
   - Added `latent_in` / `latent_out` projection support in `MoeLayer` and `NemotronHMoeArch`, enabling `nemotron-3-super-120b` (81 GB GGUF) to load and serve completions.
2. **Removed Runtime Weight Repacking (`transformer v0.5.38`, `microinfer v0.5.51`, `ADR-0001`):**
   - Eliminated load-time `Interleaved4x`/`Interleaved8x` heap `Vec<u8>` weight copies (`-523` lines in `transformer`) and removed `--no-repack` from `inf`.
   - `storage`-backed `mmap` GGUF is now the sole source of truth for immutable weights.
3. **Direct GGUF 4-Row & AVX-512 VNNI Kernels (`math2lm v0.10.17–v0.10.19`, `llmtensor v0.28.29–v0.28.32`):**
   - Added `WorkloadQ4K::dot_4row_simd` (4-row AVX-512 VNNI), `WorkloadRepacked::dot_q8_row_4x` (AVX2 + AVX-512F), and `dot_q8q8_row_nx_avx512vnni` (prefill `Gemm`).
   - Updated `matmul_f32_q4k_multi_expert` (4-row strips + `thread_local!` `Q8_K` buffer) and `matmul_f32_q8` (`m <= 4`, 4-row strips).
   - Replaced `to_vec` host copies in `MoeLayer::forward` with zero-copy `as_slice_f32` borrows (`transformer v0.5.41`).

---

## 2. Memory & Load-Time Impact (Single-Copy `mmap` vs Old Runtime Repacking)

Measured on `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf` (25.2 GB):

| Metric | Old Default (`repack=true`) | Single-Copy `mmap` (`inf v0.5.55`) | Delta |
| :--- | :--- | :--- | :--- |
| Load time | `6,747 ms` (`6.75 s`) | `1,598 ms` (`1.60 s`) | **4.2x faster** |
| RSS after load | `50,552 MB` (`50.5 GB`) | `3,818 MB` (`3.7 GB`) | **-46.7 GB RSS (13.2x smaller)** |

On `nemotron-3-super-120b` (81 GB GGUF):
- Old Default (`repack=true`): OOMs on 128 GB host (`~81 GB mmap + ~81 GB heap`).
- Single-Copy `mmap`: Ready in `6,239 ms` (`6.24 s`), `11,547 MB` (`11.3 GB`) RSS, HTTP `200` (`14` tok in `27.89s`).

---

## 3. Multi-Model Verification (`inf v0.5.55` vs `inf v0.5.51`)

Prompt: `"Explain Rust ownership in two sentences."`, `max_tokens: 64`, `temperature: 0` (after 16-token warmup):

| Model | File Size | Ready Time | RSS After Load | Completion | Wall Time | Throughput (`v0.5.55`) | vs `v0.5.51` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M` | 25.2 GB | `1,598 ms` | `3,818 MB` | 63 tok | `7,648 ms` | **`8.24 tok/s`** | `+45.1%` (`5.68 tok/s`) |
| `nemotron-3-nano-30b-a3b-rust-pruned-q8_0` | 33.2 GB | `1,598 ms` | `4,136 MB` | 64 tok | `8,006 ms` | **`7.99 tok/s`** | `+60.8%` (`4.97 tok/s`) |
| `qwen4-35b-a3b-q4_k_m` | 64.5 GB | `15,203 ms` | `14,274 MB` | 64 tok | `17,786 ms` | **`3.60 tok/s`** | `+11.1%` (`3.24 tok/s`) |

---

## 4. `/v1/bench` Kernel Profile (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M`)

- **Allocations:** `0` (`alloc_calls = 0`, `alloc_bytes = 0`, `net_alloc_bytes = 0`)
- **Core utilization:** `93.2%–94.3%` across 12 cores (`total_waste_events = 0`)
- **Top ops (`v0.5.54`, 63 tokens):**
  - `MoeExperts`: `3,071.9 ms` (`2,898` calls, `eff = 81.2%`)
  - `Gemv` (`avg_items = 3,002`): `1,577.1 ms` (`4,725` calls, `eff = 83.0%`)
  - `Gemv` (`avg_items = 9,126`): `1,435.1 ms` (`1,827` calls, `eff = 83.8%`)
  - `Gemm` (`avg_items = 2,297`): `781.0 ms` (`2,171` calls, `eff = 68.5%`)
  - `Gemv` (LM head `131,072`): `643.5 ms` (`64` calls, `eff = 91.0%`)
  - `Mamba2Scan` (`avg_items = 64`): `130.8 ms` (`1,472` calls, `eff = 60.6%`)
  - `unrouted_wall_ms`: `639.3 ms` (`7.51%`)
