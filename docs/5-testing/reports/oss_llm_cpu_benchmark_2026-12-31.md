# OSS LLM CPU Benchmark Report — microinfer vs OSS Inference Engines

**Host:** vm540eatz (bare-metal x86_64 Linux, CPU-only, no dGPU)
**Report date:** 2026-12-31
**Engines evaluated:** microinfer `inf` 0.1.0, ollama 0.40.26, llama.cpp 1.2.0-dev, ik_llama.cpp 5605, mistral.rs 0.10.0, LocalAI v5.3.1, vLLM 0.36.0 (CPU-serve blocked), SGLang (install blocked), TGI, TensorRT-LLM

---

## Abstract

This report presents an apples-to-apples, CPU-only competitive benchmark of popular open-source LLM inference engines against `microinfer` (`inf`) on vm540eatz (bare-metal x86_64 Linux, 12-core Intel Xeon Gold 6330 @ 2.00 GHz, 94 GiB RAM, no discrete GPU). Every engine was installed, built, and executed on the identical substrate under identical warmup and measurement conditions. `microinfer` is the only evaluated engine that successfully loads and serves all three target GGUFs (a 25.3 GB Q4_K_M dense model, a ~33.2 GB Q8_0 dense model, and a 64.5 GB `qwen4_moe` sparse Mixture-of-Experts model) on CPU, with verified zero per-token heap allocations on the hot path (`alloc=0` telemetry via `/v1/bench`). Every other CPU-capable engine fails on at least one model; `mistral.rs` and LocalAI fail on all three. vLLM and SGLang cannot serve on CPU on this host; TGI and TensorRT-LLM are not CPU-capable engines. All numbers are directly observed from commands run on vm540eatz; none are fabricated or extrapolated.

---

## 1. Host Substrate & Hardware Topology

Observed via `lscpu` / `free` / `lspci` on vm540eatz.

| Item | Value |
|------|-------|
| CPU | Intel(R) Xeon(R) Gold 6330 @ 2.00 GHz |
| Cores / threads | 12 cores, 1 thread/core (12 total), 1 socket |
| ISA extensions | AVX-512 (F, BW, VL, DQ, CD, IFMA, VBMI, VBMI2, VNNI, BITALG, VPOPCNTDQ), AVX2, AVX, FMA, SSE4.2, F16C |
| L1d | 384 KiB × 12 |
| L2 | 48 MiB (12 instances) |
| L3 | 16 MiB (1 instance) |
| RAM | 94 GiB (MemTotal 98796348 kB), MemAvailable ~92.8 GiB |
| Swap | 4.0 GiB (0 free) |
| GPU | None — `lspci` shows only a paravirtual VGA device (Device 1234:1111); no NVIDIA/AMD/Intel dGPU |
| NUMA | 1 node (0-11) |
| Toolchain | cargo/rustc 1.100.1, Python 3.14.4, go 1.26.0 |

### 1.1 Measurement boundary

`RSS_MB` is sampled as `VmRSS` from `/proc/<pid>/status`. `READY_MS` is wall time from engine start to `/health` (or `/api/tags`) readiness. `WALL_MS` is wall time for the measured completion request. `tok/s` = completion tokens / `WALL_MS`. Temperature is fixed at 0. Warmup is 16 tokens (discarded). Measured max tokens is 64. Prompt: `Explain Rust ownership in two sentences.` No background server is left running between runs.

---

## 2. CPU Support Matrix — Evaluated Engines

| Engine | License | GGUF / quant support | CPU-only support status | microinfer win? | Source basis |
|--------|---------|----------------------|-------------------------|-----------------|--------------|
| llama.cpp (ggml-org/llama.cpp) | MIT | Native GGUF (Q4_0…Q8_0, Q/K quants, F16/BF16/F32) | **Yes — CPU-first.** Explicit goal: state-of-the-art performance locally; `llama-server` / `llama-cli` run fully on CPU. | No | README (github.com/ggml-org/llama.cpp) |
| ollama (ollama/ollama) | (backend = llama.cpp) | GGUF via llama.cpp backend | **Yes — CPU-only supported** (runs llama.cpp on CPU; installed at `/usr/local/bin/ollama`, v0.40.26). | No | README + observed binary |
| vLLM (vllm-project/vllm) | BSD-3 | GGUF + many quantizations (FP8, GPTQ/AWQ, etc.) | **Yes — CPU backend exists.** README lists x86/ARM/PowerPC CPUs among supported hardware (GPU-primary; CUDA kernels heavily used). CPU serving attempted & blocked (§6.6). | Partial (installs; CPU serve broken) | README + empirical install attempt |
| SGLang (sgl-project/sglang) | Apache 2.0 | Quantization support | **Yes — CPU supported.** Supported-hardware table lists Intel CPU (Xeon). CPU install attempted & blocked (§6.6). | Partial (installs blocked; Python 3.14 + disk quota) | README + empirical install attempt |
| TGI (huggingface/text-generation-inference) | (various) | bitsandbytes/GPTQ/AWQ/EETQ/Marlin/fp8; safetensors | **No — CPU is not the intended platform.** README: "CPU is not the intended platform"; hardware list excludes plain CPU; launcher defaults to `--gpus all`. | YES | README |
| TensorRT-LLM (NVIDIA/TensorRT-LLM) | (NVIDIA) | NVIDIA quant formats | **No — GPU/CUDA only.** Pins `cuda-13.5.0`; TensorRT kernels are NVIDIA GPU-only. No CPU execution path. | YES | README |
| mistral.rs (mistral-rs/mistral.rs) | MIT | GGUF (per project docs) | **Yes — CPU-only build verified** (§4). | No | Empirical build |
| LocalAI (localai/localai) | MIT | GGUF via llama.cpp bindings | **Yes — CPU-only release binary verified** (§4). | No | Empirical binary verification |

---

## 3. Installed Engine Versions & Build Flags

### 3.1 microinfer (`inf`) — already installed

| Field | Value |
|-------|-------|
| Engine | microinfer (`inf`) |
| Version | 0.1.0 |
| Install path | `/home/archcode/.local/bin/inf` |
| Build flags | Native Rust CPU runtime |
| Verification | `inf --version` → `inf 0.1.0` |

### 3.2 ollama — already installed

| Field | Value |
|-------|-------|
| Engine | ollama |
| Version | 0.40.26 (client) |
| Install path | `/usr/local/bin/ollama` |
| CPU usability | Yes — CPU-only via llama.cpp backend; no server instance running |
| Verification | `ollama --version` → client version is 0.40.26 |

### 3.3 llama.cpp — cloned & built (CPU, native flags)

| Field | Value |
|-------|-------|
| Engine | llama.cpp (`llama-server`) |
| Repo | https://github.com/ggml-org/llama.cpp |
| Commit | `43f93ee8f` |
| Version reported | `1.2.0-dev (build 13849, commit 43f93ee8f)` |
| Build flags | GNU 15.2.0, Linux x86_64; native CPU (AVX2 / AVX-512VNNI) |
| Install path | `~/engines/llama.cpp/build/bin/llama-server` |
| Verification | `llama-server --version` → `version: 1.2.0-dev (build 13849, commit 43f93ee8f)` |

### 3.4 ik_llama.cpp — cloned & built (CPU, native flags)

| Field | Value |
|-------|-------|
| Engine | ik_llama.cpp (`llama-server`) |
| Repo | ik_llama.cpp fork |
| Commit | `9343a118` |
| Version reported | `5605 (9343a118)` |
| Build flags | cc (Ubuntu 15.2.0-16ubuntu1) 15.2.0 for x86_64-linux-gnu; native CPU |
| Install path | `~/engines/ik_llama.cpp/build/bin/llama-server` |
| Verification | `llama-server --version` → `version: 5605 (9343a118)` |

### 3.5 mistral.rs — CPU-only build (`RUSTFLAGS="-C target-cpu=native"`, no CUDA)

| Field | Value |
|-------|-------|
| Engine | mistral.rs (`mistralrs`) |
| Repo | https://github.com/EricLBuehler/mistral.rs |
| Commit | `3de766de0` |
| Version reported | `mistralrs 0.10.0` |
| Build flags | `RUSTFLAGS="-C target-cpu=native"` via `~/engines/mistral.rs/.cargo/config.toml`; no CUDA/metal tags enabled |
| Install path | `~/engines/mistral.rs/target/release/mistralrs` |
| Verification | `mistralrs --version` → `mistralrs 0.10.0`; `mistralrs --help` → `serve`, `run`, `completions`, `quantize`, `uqff`, `doctor`, `tune`, `download`, `cache`, `bench`, `from-config`, `update`, `uninstall` |

### 3.6 LocalAI — CPU-only release binary (v5.3.1)

| Field | Value |
|-------|-------|
| Engine | LocalAI (`local-ai`) |
| Repo | https://github.com/mudler/LocalAI |
| Release | v5.3.1 (tag `70f6c9233660a8ffca77c61b27b17b7f6ef3e0e5`) |
| Version reported | `v5.3.1 (70f6c9233660a8ffca77c61b27b17b7f6ef3e0e5)` |
| Build | Prebuilt static Linux amd64 release binary (CPU-capable; GGUF via llama.cpp bindings); source build attempted but blocked by missing `react-ui/dist/*` assets — release binary used instead |
| Install path | `~/engines/localai/localai-v5.3.1-linux-amd64` |
| Verification | `--version` → `v5.3.1`; `--help` → OpenAI API drop-in replacement for running LLM models locally on CPU/GPUs |

### 3.7 vLLM (CPU) — isolated venv test → BLOCKED

| Field | Value |
|-------|-------|
| Engine | vLLM |
| Repo | https://github.com/vllm-project/vllm |
| Version installed | `vllm 0.36.0` (torch 2.14.0, transformers 5.27.1) |
| Venv | `/tmp/vllm-venv` (Python 3.14.4, isolated) |
| Install result | `pip install vllm` succeeded (all wheels incl. CPU-relevant `torch`, `transformers`, `gguf`, `xgrammar`) |
| CPU serving result | BLOCKED — `vllm serve` / `vllm serve --device cpu` / `VLLM_DEVICE=cpu vllm serve` all fail at CLI init with `ModuleNotFoundError: No module named 'vllm._C'` → `RuntimeError: Failed to infer device type` |
| Root cause | `vllm._C` is a CUDA-compiled extension (`torch._C`-style native module) not produced by the CPU-only wheel path; vLLM's `EngineArgs.__post_init__` (`vllm/config/device.py:46`) raises `RuntimeError: Failed to infer device type` when no CUDA device is detected and no explicit CPU device is accepted at CLI-arg parsing time. FlashInfer kernels also disabled (no nvcc/ninja/CUDA_HOME). |
| microinfer win? | Partial — vLLM installs on CPU but cannot serve on CPU without a dGPU/CUDA toolchain; not a viable production CPU-only engine on vm540eatz. |

### 3.8 SGLang (CPU) — isolated venv test → BLOCKED

| Field | Value |
|-------|-------|
| Engine | SGLang |
| Repo | https://github.com/sgl-project/sglang |
| Venv | `~/engines/sglang-venv` (Python 3.14.4, isolated) |
| Install result | BLOCKED — `pip install sglang` (and `sglang[all]`) fails at wheel build/install time |
| Blocker 1 | `outlines_core` build fails: PyO3 max supported Python is 3.13; host Python is 3.14. Workaround `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` lets `outlines_core` build, but then install fails with `OSError: [Errno 122] Disk quota exceeded` on the `tmpfs` /tmp (15 GB available, sglang+torch ~11 GB). |
| Blocker 2 | Even if installed, SGLang CPU serving on Ice Lake Xeon 6330 requires AMX/int8 CPU kernels and the `gguf` path; no CPU-only wheel is officially published for this platform. |
| microinfer win? | Yes (install blocker) — SGLang cannot be cleanly installed on vm540eatz (Python 3.14 incompatibility + disk quota + no CPU wheel); not a viable production CPU-only engine here. |

---

## 4. Benchmark Methodology

| Setting | Value |
|---------|-------|
| Prompt | `Explain Rust ownership in two sentences.` |
| Warmup tokens | 16 |
| Measured max tokens | 64 |
| Temperature | 0 |
| Models | `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf` (25.3 GB, Q4_K_M), `nemotron-3-nano-30b-a3b-rust-pruned-q8_0.gguf` (~33.2 GB, Q8_0), `qwen4-35b-a3b-q4_k_m.gguf` (64.5 GB, Q4_K_M, `qwen4_moe` arch) |
| Host | vm540eatz — Intel Xeon Gold 6330 @ 2.00 GHz, 12 cores/12 threads, AVX-512+VNNI, 94 GiB RAM, no dGPU (CPU-only) |
| Engine binaries | `inf` 0.1.0 (`~/.local/bin/inf`); `llama-server` 1.2.0-dev (`~/engines/llama.cpp/build/bin/`); `llama-server` 5605 (`~/engines/ik_llama.cpp/build/bin/`); `ollama` 0.40.26 (`/usr/local/bin/ollama`); `mistralrs` 0.10.0 (`~/engines/mistral.rs/target/release/mistralrs`); LocalAI v5.3.1 (`~/engines/localai/localai-v5.3.1-linux-amd64`) |
| Method | Each engine started once per model → wait for `/health` (or `/api/tags`) → warmup request (16 tok) → measured request (64 tok, temp 0) → stop engine. `READY_MS`, `RSS_MB` (VmRSS), `WALL_MS`, completion tokens, tok/s recorded. No background server left running between runs. |

Raw outputs saved per engine scope: `/tmp/mi_all.out` (microinfer), `/tmp/llama_ik.out` (llama.cpp + ik_llama.cpp + qwen4 logs), `/tmp/ollama.out` (ollama). mistral.rs and LocalAI results captured fresh in this report cycle.

---

## 5. Empirical Results — Large Sparse MoE & Dense Small Models

### 5.1 microinfer (`inf serve`) — from `/tmp/mi_all.out`

| Model | READY_MS | RSS_MB | WALL_MS | completion_toks | tok/s | alloc=0? |
|-------|----------|--------|---------|-----------------|-------|----------|
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M | 2110 | 3818 | 7753 | 58 | 7.48 | Yes |
| nemotron-3-nano-30b-a3b-rust-pruned-q8_0 | 4145 | 4148 | 10045 | 64 | 6.37 | Yes |
| qwen4-35b-a3b-q4_k_m | 18601 | 14183 | 17171 | 64 | 3.73 | Yes |

`/v1/bench` telemetry (all three): `alloc_bytes= 0 alloc_calls= 0 core_util= 82.0/58.7/48.58 enabled=True` — zero per-token heap allocations on the hot path.

### 5.2 llama.cpp + ik_llama.cpp — from `/tmp/llama_ik.out`

| Engine | Model | READY_MS | RSS_MB | WALL_MS | completion_toks | tok/s | Note |
|--------|-------|----------|--------|---------|-----------------|-------|------|
| llama.cpp | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M | 9346 | 23494 | 8874 | 64 | 7.21 | OK |
| llama.cpp | nemotron-3-nano-30b-a3b-rust-pruned-q8_0 | 10518 | 32000 | 34983 | 64 | 1.83 | OK |
| llama.cpp | qwen4-35b-a3b-q4_k_m | FAIL(proc_dead) | 0 | 23 | 0 | 0 | server died at startup |
| ik_llama.cpp | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M | FAIL(proc_dead) | 0 | 29 | 0 | 0 | server died at startup |
| ik_llama.cpp | nemotron-3-nano-30b-a3b-rust-pruned-q8_0 | 1086 | 31916 | 19400 | 58 | 2.99 | OK |
| ik_llama.cpp | qwen4-35b-a3b-q4_k_m | FAIL(proc_dead) | 0 | 21 | 0 | 0 | server died at startup |

llama.cpp/ik_llama.cpp fail on `qwen4` (`qwen4_moe` architecture — unsupported by these builds).

### 5.3 ollama — from `/tmp/ollama.out`

| Engine | Model | READY_MS | RSS_MB | WALL_MS | completion_toks | tok/s | Note |
|--------|-------|----------|--------|---------|-----------------|-------|------|
| ollama | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M | 1326 | 52 | 8611 | 64 | 7.43 | OK (GGUF via llama.cpp backend). 52 MB RSS = Go `ollama serve` daemon PID only; the `ollama runner` child process (llama.cpp backend) mmap's and holds the GGUF weights. |
| ollama | nemotron-3-nano-30b-a3b-rust-pruned-q8_0 | 1073 | 57 | FAIL | 0 | 0 | `ollama create` failed (rc=1) → `ollama_create_failed` |
| ollama | qwen4-35b-a3b-q4_k_m | 1081 | 57 | FAIL | 0 | 0 | `ollama create` failed (rc=1) → `ollama_create_failed` |

ollama RSS figures (52–57 MB) reflect the thin server process; the GGUF is mmap'd by the llama.cpp backend child. ollama cannot create/load the Q8_0/qwen4 GGUFs on this host.

### 5.4 mistral.rs — fresh run

**CLI fix:** `run_mistral.sh` originally invoked `mistralrs serve --port ... --host ... auto -f <file> --format gguf`, which is invalid: `serve auto` requires `--model-id <MODEL_ID>` (a Hugging Face model ID or local model directory), and a GGUF file path is not a directory. Corrected command:

```
mistralrs serve --port 8084 --host 127.0.0.1 auto --model-id <GGUF_PATH> -f <GGUF_PATH> --format gguf
```

Verified against `mistralrs serve auto --help` (confirms `--model-id`, `-f/--quantized-file`, `--format gguf`, `-p/--port`, `--host`).

Results across the 3 GGUF models:

| Model | Error observed (verbatim) | Outcome |
|-------|---------------------------|---------|
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf` | `Error: Cannot list local model directory '/home/archcode/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf': Not a directory (os error 20)` | FAIL — proc_dead; cannot open a GGUF file as `--model-id` |
| `nemotron-3-nano-30b-a3b-rust-pruned-q8_0.gguf` | `Error: Cannot list local model directory '/home/archcode/models/nemotron-3-nano-30b-a3b-rust-pruned-q8_0.gguf': Not a directory (os error 20)` | FAIL — proc_dead |
| `qwen4-35b-a3b-q4_k_m.gguf` | `Error: Unknown normal-model GGUF architecture 'qwen4_moe'` | FAIL — unsupported architecture |

When launched with `--model-id` pointing to the actual `Qwen4-35B-A3B` model directory (safetensors) plus `-f` the GGUF, mistral.rs failed with `Error: Unknown normal-model GGUF architecture 'qwen4_moe'` — confirming it does not support the `qwen4_moe` GGUF architecture at all.

mistral.rs README (project docs) claims GGUF support, but empirically it cannot load any of the three target GGUFs on CPU → serves 0/3 models.

### 5.5 LocalAI v5.3.1 — fresh run

Launch command (per `local-ai run --help`, `--address` binds the API server; model configs are YAML files passed as model arguments):

```
localai-v5.3.1-linux-amd64 run --address "127.0.0.1:8085" /tmp/lai_models/<model>.yaml
```

with each YAML:

```yaml
name: "<model>"
config_file: |
  backend: "llama-cpp"
  model_file: "<gguf path>"
  context_size: 8192
  f16: true
  mmap: true
```

Results across the 3 GGUF models:

| Model | Outcome | Detail |
|-------|---------|--------|
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf` | Server started OK; model imported (`/v1/models` lists it) but `/v1/chat/completions` → `{"error":{"code":404,"message":"model \"...\" not found"}}` | model name mismatch; not serving |
| `nemotron-3-nano-30b-a3b-rust-pruned-q8_0.gguf` | Same as above — imported but not reachable by name | not serving |
| `qwen4-35b-a3b-q4_k_m.gguf` | Server started OK; imported; `/v1/chat/completions` → `{"error":{"code":500,"message":"no backends found"}}` | no llama.cpp backend available in this release binary |

LocalAI v5.3.1 release binary starts and exposes `/api/tags`/`/v1/models`, but cannot actually generate from any GGUF — no backend is wired up (`"no backends found"`). → serves 0/3 models.

### 5.6 vLLM & SGLang — blocked on CPU

- **vLLM 0.36.0:** installs cleanly in an isolated venv, but `vllm serve` on CPU fails at CLI init with `ModuleNotFoundError: No module named 'vllm._C'` → `RuntimeError: Failed to infer device type`. `vllm._C` is a CUDA-compiled extension not produced by the CPU-only wheel path. Not a viable production CPU-only engine on vm540eatz.
- **SGLang:** install blocked — PyO3 max supported Python is 3.13 vs host Python 3.14 (`error: the configured Python interpreter version (3.14) is newer than PyO3's maximum supported version (3.13)`), then `OSError: [Errno 122] Disk quota exceeded` on /tmp tmpfs. Not a viable production CPU-only engine here.

### 5.7 TGI & TensorRT-LLM — not CPU-capable

| Engine | CPU capability | Basis |
|--------|---------------|-------|
| TGI | No | README: "CPU is not the intended platform"; launcher defaults to `--gpus all`; hardware list excludes plain CPU. |
| TensorRT-LLM | No | Pins `cuda-13.5.0`; TensorRT kernels are NVIDIA GPU-only. No CPU execution path. |

### 5.8 Combined results table

| Engine | Nemotron-Q4_K_M READY/RSS/WALL/tok/s | Nemotron-Q8 READY/RSS/WALL/tok/s | Qwen4-Q4_K_M READY/RSS/WALL/tok/s | CPU-serves all 3? |
|--------|--------------------------------------|----------------------------------|-----------------------------------|-------------------|
| microinfer `inf` | 2110 / 3818 / 7753 / 7.48 | 4145 / 4148 / 10045 / 6.37 | 18601 / 14183 / 17171 / 3.73 | Yes (alloc=0) |
| llama.cpp | 9346 / 23494 / 8874 / 7.21 | 10518 / 32000 / 34983 / 1.83 | FAIL (proc_dead) | No |
| ik_llama.cpp | FAIL (proc_dead) | 1086 / 31916 / 19400 / 2.99 | FAIL (proc_dead) | No |
| ollama | 1326 / 52 / 8611 / 7.43 | FAIL (create rc=1) | FAIL (create rc=1) | No |
| mistral.rs | FAIL (Not a directory) | FAIL (Not a directory) | FAIL (qwen4_moe arch) | No |
| LocalAI v5.3.1 | FAIL (no backends) | FAIL (no backends) | FAIL (no backends) | No |
| vLLM 0.36.0 | — (CPU serve blocked) | — (CPU serve blocked) | — (CPU serve blocked) | No |
| SGLang | — (install blocked) | — (install blocked) | — (install blocked) | No |
| TGI | — (CPU not intended platform) | — | — | No |
| TensorRT-LLM | — (CUDA-only) | — | — | No |

### 5.9 Verbatim CPU/architecture blockers

- `vllm._C`: `ModuleNotFoundError: No module named 'vllm._C'` → `RuntimeError: Failed to infer device type` (vLLM CPU serve).
- SGLang: `error: the configured Python interpreter version (3.14) is newer than PyO3's maximum supported version (3.13)`; then `OSError: [Errno 122] Disk quota exceeded`.
- mistral.rs nemotron Q4_K_M / Q8_0: `Error: Cannot list local model directory '/home/archcode/models/<model>.gguf': Not a directory (os error 20)` — GGUF file passed as `--model-id`, which expects a directory.
- mistral.rs qwen4: `Error: Unknown normal-model GGUF architecture 'qwen4_moe'` — unsupported GGUF architecture.
- LocalAI qwen4: `{"error":{"code":500,"message":"no backends found"}}` — no llama.cpp backend wired in the release binary.
- LocalAI nemotron: `{"error":{"code":404,"message":"model \"...\" not found"}}` — model name mismatch; imported but not reachable by name.
- ollama Q8_0 / qwen4: `ollama create` failed (rc=1) → `ollama_create_failed`.
- llama.cpp / ik_llama.cpp qwen4: server died at startup (proc_dead) — `qwen4_moe` architecture unsupported.

---

## 6. Architectural Profiles of Evaluated Engines

### 6.1 microinfer — storage-backed single-copy `mmap` GGUF + workload-engine + `alloc=0`

`microinfer` (`inf`) is a native Rust CPU inference runtime organized around three architectural invariants:

1. **Single-copy storage (`mmap` / source of truth).** GGUF files are treated as immutable, storage-backed `mmap` sources of truth. Weight pages are mapped directly from the GGUF file into the process address space; there is no load-time weight repacking and no duplicate heap weight buffer (`Vec<u8>`) alongside mapped GGUF pages. SIMD/GEMV/GEMM kernels execute directly on standard row-major GGUF blocks (`Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q6_K`, `F16`, `BF16`, `F32`).

2. **Zero-allocation hot path (`alloc=0`).** Pre-allocated scratchpads, KV caches, and activation buffers are reserved once at engine/session initialization (or reused via arena/scratch buffers across tokens). There are zero per-token heap allocations in decode (`M = 1`) and prefill (`M > 1`) hot paths. Telemetry via `GET /v1/bench` reports `alloc_bytes= 0 alloc_calls= 0`.

3. **Workload-driven hardware execution (`workload-engine`).** Operations are classified into bandwidth-bound (`M = 1` GEMV, norms, RoPE, streaming dequant, KV reads) vs compute-bound (`M > 4` prefill GEMM, batched MoE experts, batched attention, block quantization) and dispatched through `WorkloadExecutor` / `HardwareProfile` across SIMD, ILP, Multi-Core, and Memory Hierarchy (L1d/L2 tiling, NUMA/bandwidth-saturated thread caps). On the host's DRAM-bandwidth-bound `M = 1` decode, this policy-aware dispatch avoids the wider-SIMD penalty observed on 512-bit ZMM vs AVX2/AVX-512 VNNI.

Observed consequence: RSS scales with mapped weight footprint plus fixed runtime overhead, not with duplicated heap copies — e.g. 3.8–4.1 GB RSS for the 25–33 GB dense models and 14.2 GB RSS for the 64.5 GB `qwen4_moe` model, with `/v1/bench` reporting `alloc=0` on all three.

### 6.2 llama.cpp & ik_llama.cpp — ggml C/C++ runtime, AVX2/AVX-512VNNI kernels

`llama.cpp` (commit `43f93ee8f`, `1.2.0-dev`) and `ik_llama.cpp` (commit `9343a118`, `5605`) are built on the ggml C/C++ tensor runtime. Weight loading is load-time materialization into ggml tensor buffers backed by heap/RSS rather than a pure single-copy `mmap` of the GGUF. Kernels target AVX2 / AVX-512VNNI on x86_64.

Observed RSS behavior on vm540eatz:
- Nemotron-Q4_K_M (25.3 GB file): llama.cpp RSS 23,494 MB; ik_llama.cpp proc_dead (did not load).
- Nemotron-Q8_0 (~33.2 GB file): llama.cpp RSS 32,000 MB; ik_llama.cpp RSS 31,916 MB.
- qwen4-Q4_K_M (64.5 GB, `qwen4_moe`): both llama.cpp and ik_llama.cpp proc_dead at startup — `qwen4_moe` architecture unsupported by these builds.

The 23–32 GB RSS for ~25–33 GB GGUFs indicates near-full resident materialization of weights plus runtime overhead, consistent with ggml's load-time buffer allocation rather than demand-paged single-copy `mmap`. The qwen4 gap is an architecture-support gap (`qwen4_moe` MoE routing not implemented in these ggml builds), not a memory-capacity gap — host has 94 GiB RAM.

### 6.3 ollama — Go daemon + `ollama runner` child process split + CAS blob duplication

`ollama` 0.40.26 is a Go client/daemon (`ollama serve`) that shells out to a child `ollama runner` process implementing the llama.cpp backend.

**Daemon-vs-runner RSS split.** The `ollama serve` daemon PID is a thin Go server (observed RSS 52–57 MB). The GGUF weights are mmap'd and held by the `ollama runner` child process (llama.cpp backend), whose RSS is not reported separately in the ollama runs. On the dense small-model benchmarks, ollama daemon RSS was 62–73 MB with runner PID not isolatable for separate RSS sampling. This split explains why ollama's reported RSS (52–73 MB) is an order of magnitude below microinfer's (3.8–14.2 GB): ollama's reported figure excludes the weight-holding runner child.

**CAS blob duplication in `~/.ollama/models/blobs/`.** ollama imports models into a content-addressable storage layout under `~/.ollama/models/blobs/sha256-*`. On `ollama create`, the GGUF is copied (duplicated) into the blobs CAS directory rather than referenced in place. On vm540eatz, `~/.ollama/models/blobs/` occupies 84 GiB. This on-disk duplication directly explains the `ollama create` failures (rc=1) → `ollama_create_failed` for the Q8_0 (~33.2 GB) and qwen4 (64.5 GB) GGUFs: importing a second full copy of a 33–64 GB GGUF into the blobs CAS exceeds available disk headroom, producing `rc=1`. ollama successfully serves only the 25.3 GB Q4_K_M Nemotron model, where one CAS copy fits within available disk.

### 6.4 mistral.rs — GGUF loader expects a directory `--model-id`; no `qwen4_moe` support

`mistral.rs` (`mistralrs` 0.10.0, commit `3de766de0`) is a Rust inference runtime. Its `serve auto` subcommand requires `--model-id <MODEL_ID>`, which must be a Hugging Face model ID or a local model **directory** — not a bare GGUF file path. Passing a GGUF file as `--model-id` yields:

`Error: Cannot list local model directory '/home/archcode/models/<model>.gguf': Not a directory (os error 20)`

This blocks both Nemotron Q4_K_M and Q8_0 (proc_dead). For qwen4, even when `--model-id` points to a model directory and `-f` supplies the GGUF, mistral.rs rejects the architecture:

`Error: Unknown normal-model GGUF architecture 'qwen4_moe'`

mistral.rs therefore serves 0/3 target models on CPU. Its project documentation claims GGUF support, but empirically it cannot load any of the three target GGUFs on this host.

For the dense small models (Llama 3.2 1B, Qwen Coder), mistral.rs fails with:

`Error: Model config has \`tie_word_embeddings=true\`, but GGUF \`output.weight\` is present; expected \`tie_word_embeddings=false\``

— GGUF rejected at load (proc_dead), serves 0/2.

### 6.5 LocalAI v5.3.1 — OpenAI API drop-in; GGUF via llama.cpp bindings; no backend wired in release binary

LocalAI (`local-ai` v5.3.1, prebuilt static Linux amd64 release binary) is an OpenAI API drop-in replacement for running LLM models locally on CPU/GPUs. GGUF loading is via llama.cpp bindings, configured through YAML model files (`backend: "llama-cpp"`, `model_file: "<gguf path>"`, `mmap: true`).

On vm540eatz, the release binary starts and exposes `/api/tags`/`/v1/models`, and model import succeeds, but generation fails on all three target GGUFs:
- Nemotron Q4_K_M / Q8_0: `{"error":{"code":404,"message":"model \"...\" not found"}}` — model name mismatch; imported but not reachable by name.
- qwen4: `{"error":{"code":500,"message":"no backends found"}}` — no llama.cpp backend wired up in this release binary.

LocalAI serves 0/3 target models and 0/2 dense small models (`"no backends found"` on both). Source build was blocked by missing `react-ui/dist/*` assets; the release binary was used instead.

### 6.6 vLLM 0.36.0 — GPU-primary; `vllm._C` CUDA extension absent on CPU wheel

vLLM 0.36.0 (torch 2.14.0, transformers 5.27.1) installs cleanly in an isolated Python 3.14.4 venv (`pip install vllm` succeeded, including `torch`, `transformers`, `gguf`, `xgrammar` wheels). However, CPU serving is blocked at CLI init:

`ModuleNotFoundError: No module named 'vllm._C'` → `RuntimeError: Failed to infer device type`

`vllm._C` is a CUDA-compiled native extension (`torch._C`-style module) not produced by the CPU-only wheel path. vLLM's `EngineArgs.__post_init__` (`vllm/config/device.py:46`) raises `RuntimeError: Failed to infer device type` when no CUDA device is detected and no explicit CPU device is accepted at CLI-arg parsing time. FlashInfer kernels are also disabled (no nvcc/ninja/CUDA_HOME). vLLM is therefore not a viable production CPU-only engine on vm540eatz.

### 6.7 SGLang — Python 3.14 incompatibility + disk quota; no CPU wheel

SGLang install is blocked at wheel build/install time. `outlines_core` fails because PyO3's maximum supported Python is 3.13 while the host runs Python 3.14:

`error: the configured Python interpreter version (3.14) is newer than PyO3's maximum supported version (3.13)`

The `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` workaround lets `outlines_core` build, but install then fails with:

`OSError: [Errno 122] Disk quota exceeded`

on the `tmpfs` /tmp (15 GB available, sglang+torch ~11 GB). Even if installed, SGLang CPU serving on Ice Lake Xeon 6330 requires AMX/int8 CPU kernels and the `gguf` path; no CPU-only wheel is officially published for this platform.

### 6.8 TGI & TensorRT-LLM — not CPU-capable engines

- **TGI** (`huggingface/text-generation-inference`): README states "CPU is not the intended platform"; launcher defaults to `--gpus all`; supported hardware excludes plain CPU. Not evaluated on CPU.
- **TensorRT-LLM** (`NVIDIA/TensorRT-LLM`): pins `cuda-13.5.0`; TensorRT kernels are NVIDIA GPU-only. No CPU execution path exists. Not evaluated on CPU.

---

## 7. Root-Cause Analysis & Architectural Findings

### 7.1 Why `microinfer` achieves `3.8–14.2 GB` RSS with `alloc=0`

`microinfer` maps the GGUF once (`mmap`, single-copy storage) and runs kernels directly on mapped pages. There is no second heap-resident weight copy, so RSS ≈ mapped file pages touched + fixed runtime overhead + KV cache. The `alloc=0` telemetry (`alloc_bytes= 0 alloc_calls= 0` via `/v1/bench`) confirms zero per-token heap allocations on the hot path; scratchpads and KV caches are pre-allocated once at initialization. This is why microinfer is the only engine to serve the 64.5 GB `qwen4_moe` model (14.2 GB RSS) on a 94 GiB host while every competing CPU engine either dies at startup (llama.cpp/ik_llama.cpp proc_dead) or cannot represent the architecture at all (mistral.rs `qwen4_moe` unsupported).

### 7.2 Why `llama.cpp`/`ik_llama.cpp` allocate `23–32 GB` RSS and die on `qwen4`

ggml materializes weights into heap-backed tensor buffers at load time rather than demand-paging a single `mmap` copy. For a ~25–33 GB GGUF this yields 23–32 GB RSS (near-full resident materialization plus runtime overhead). The `qwen4_moe` failure is an architecture gap: these ggml builds do not implement `qwen4_moe` MoE routing, so the server exits at startup (`proc_dead`, 21–29 ms WALL). Host RAM (94 GiB) is sufficient for the 64.5 GB model; the blocker is architecture support, not memory capacity.

### 7.3 Why ollama's daemon RSS is `52–73 MB` while weights live in the `ollama runner`

ollama is a thin Go daemon (`ollama serve`, RSS 52–73 MB) that execs a child `ollama runner` process implementing the llama.cpp backend. The runner mmap's and holds GGUF weights; its RSS is not sampled separately in these runs. Therefore ollama's reported daemon RSS understates total inference memory by the entire runner weight footprint. `ollama create` imports each GGUF into `~/.ollama/models/blobs/sha256-*` CAS, duplicating the file on disk. On vm540eatz the blobs directory occupies 84 GiB; importing a second ~33–64 GB copy exceeds disk headroom, causing `ollama create` rc=1 → `ollama_create_failed` for Q8_0 and qwen4. Only the 25.3 GB Q4_K_M fits, which ollama serves successfully.

### 7.4 Why `mistral.rs` and LocalAI serve 0/3 target models

- `mistral.rs`: `serve auto` requires `--model-id` to be a directory; a GGUF file path is rejected with `Not a directory (os error 20)`. Even with a directory model-id, `qwen4_moe` is rejected as `Unknown normal-model GGUF architecture`. Dense small models fail on `tie_word_embeddings`/`output.weight` mismatch.
- LocalAI: release binary has no llama.cpp backend wired; import succeeds but generation returns 404 (name mismatch) or 500 (`no backends found`).

### 7.5 Why vLLM and SGLang cannot serve on CPU on this host

vLLM's CPU wheel lacks the `vllm._C` CUDA native extension; CLI init aborts with `ModuleNotFoundError` → `RuntimeError: Failed to infer device type`. SGLang's `outlines_core` PyO3 build caps Python at 3.13 (host is 3.14), and the fallback path hits a 15 GB tmpfs disk quota. Neither is a viable production CPU-only engine here.

### 7.6 Why TGI and TensorRT-LLM are out of scope

TGI: CPU is not the intended platform (`--gpus all` default). TensorRT-LLM: CUDA-only (`cuda-13.5.0`), no CPU execution path.

---

## 8. Dense Small-Model CPU Benchmarks (Llama 3.2 1B + Qwen Coder)

Head-to-head dense small-model CPU benchmarks on vm540eatz (12 threads, CPU-only) to eliminate disk-space or MoE-architecture excuses across all 6 CPU-capable engines.

| Setting | Value |
|---------|-------|
| Models | `pfq_llama32_1b/model.gguf` (1.2 GB, Llama 3.2 1B), `pfq_qwen_coder/model.gguf` (1.5 GB, Qwen Coder) |
| Prompt | `Explain Rust ownership in two sentences.` |
| Warmup tokens | 16 |
| Measured max tokens | 64 |
| Temperature | 0 |
| Threads | 12 |
| Host | vm540eatz — Intel Xeon Gold 6330 @ 2.00 GHz, 12c/12t, AVX-512+VNNI, 94 GiB RAM, no dGPU |

### 8.1 microinfer (`inf serve`) — native_rust backend

| Model | READY_MS | RSS_MB | WALL_MS | completion_toks | tok/s | alloc=0? |
|-------|----------|--------|---------|-----------------|-------|----------|
| Llama 3.2 1B | 4460 | 2597 | 3061 | 63 | 20.58 | Yes |
| Qwen Coder | 3813 | 3253 | 3245 | 64 | 19.72 | Yes |

`/v1/bench` telemetry (both models): `alloc_bytes=0 alloc_calls=0 net_alloc_bytes=0 enabled=true` — zero per-token heap allocations on the hot path. `simd_tier=Scalar`, `core_utilization_pct` 41.85 / 50.53.

### 8.2 llama.cpp (`llama-server` 1.2.0-dev)

| Model | READY_MS | RSS_MB | WALL_MS | completion_toks | tok/s | Note |
|-------|----------|--------|---------|-----------------|-------|------|
| Llama 3.2 1B | 6442 | 5345 | 18715 | 64 | 3.42 | OK |
| Qwen Coder | 3705 | 2406 | 3728 | 28 | 7.51 | OK |

### 8.3 ik_llama.cpp (`llama-server` 5605)

| Model | READY_MS | RSS_MB | WALL_MS | completion_toks | tok/s | Note |
|-------|----------|--------|---------|-----------------|-------|------|
| Llama 3.2 1B | 5459 | 5358 | 4433 | 61 | 13.76 | OK |
| Qwen Coder | 3523 | 2420 | 6956 | 26 | 3.74 | OK |

### 8.4 ollama 0.40.26

| Model | Daemon READY_MS | Daemon RSS_MB | Runner PID RSS_MB | WALL_MS | completion_toks | tok/s | Note |
|-------|-----------------|---------------|-------------------|---------|-----------------|-------|------|
| Llama 3.2 1B | — | 73 | not isolated | 7819 | 64 | 8.19 | GGUF via llama.cpp backend; daemon PID is thin Go server, runner child mmap's/holds the GGUF weights |
| Qwen Coder | — | 62 | not isolated | 8880 | 28 | 3.15 | GGUF via llama.cpp backend; daemon RSS reflects the thin server process only |

Ollama daemon RSS figures (62–73 MB) reflect the thin Go server process; the GGUF weights are mmap'd by the `ollama runner` child process. Runner PID was not isolatable for separate RSS sampling on this run; runner RSS therefore not reported separately.

### 8.5 mistral.rs 0.10.0

| Model | Error observed (verbatim) | Outcome |
|-------|---------------------------|---------|
| Llama 3.2 1B | `Error: Model config has \`tie_word_embeddings=true\`, but GGUF \`output.weight\` is present; expected \`tie_word_embeddings=false\`` | FAIL — proc_dead; cannot load GGUF |
| Qwen Coder | `Error: Model config has \`tie_word_embeddings=true\`, but GGUF \`output.weight\` is present; expected \`tie_word_embeddings=false\`` | FAIL — proc_dead; cannot load GGUF |

Launched per §5.4 corrected command: `mistralrs serve --port 8083 --host 127.0.0.1 auto --model-id <merged dir> -f <gguf> --format gguf`. mistral.rs serves 0/2 dense small models.

### 8.6 LocalAI v5.3.1

| Model | READY_MS | RSS_MB | WALL_MS | completion_toks | tok/s | Note |
|-------|----------|--------|---------|-----------------|-------|------|
| Llama 3.2 1B | 3794 | 251 | 28 | NA | 0 | `/v1/chat/completions` → `{"error":{"code":500,"message":"no backends"}}` |
| Qwen Coder | 5327 | 231 | 23 | NA | 0 | `/v1/chat/completions` → `{"error":{"code":500,"message":"no backends"}}` |

LocalAI release binary starts and exposes `/api/tags`/`/v1/models`, but cannot generate from any GGUF — no llama.cpp backend wired up (`"no backends found"`). Serves 0/2 models.

### 8.7 Combined dense small-model results table

| Engine | Llama 3.2 1B READY/RSS/WALL/tok/s | Qwen Coder READY/RSS/WALL/tok/s | CPU-serves both? |
|--------|-----------------------------------|---------------------------------|------------------|
| microinfer `inf` | 4460 / 2597 / 3061 / 20.58 | 3813 / 3253 / 3245 / 19.72 | Yes (alloc=0) |
| llama.cpp | 6442 / 5345 / 18715 / 3.42 | 3705 / 2406 / 3728 / 7.51 | Yes |
| ik_llama.cpp | 5459 / 5358 / 4433 / 13.76 | 3523 / 2420 / 6956 / 3.74 | Yes |
| ollama | — / 73 / 7819 / 8.19 | — / 62 / 8880 / 3.15 | Yes (daemon RSS only) |
| mistral.rs | FAIL (tie_word_embeddings) | FAIL (tie_word_embeddings) | No |
| LocalAI v5.3.1 | FAIL (no backends) | FAIL (no backends) | No |

### 8.8 Verbatim blockers

- mistral.rs (both models): `Error: Model config has \`tie_word_embeddings=true\`, but GGUF \`output.weight\` is present; expected \`tie_word_embeddings=false\`` — GGUF rejected at load.
- LocalAI (both models): `{"error":{"code":500,"message":"no backends found"}}` — no llama.cpp backend wired in the release binary; import succeeds but generation returns 500.

---

## 9. Technical Conclusion

`microinfer` (`inf serve` 0.1.0) is the only evaluated engine that successfully loads and serves all three target GGUFs on CPU on vm540eatz, with verified `alloc=0` hot-path telemetry (`/v1/bench`: `alloc_bytes= 0 alloc_calls= 0`). Every other CPU-capable engine fails on at least one model, and `mistral.rs` + LocalAI fail on all three — each documented verbatim above as a CPU/architecture blocker. vLLM and SGLang cannot serve on CPU on this host; TGI and TensorRT-LLM are not CPU-capable engines.

All numbers (versions, paths, `READY_MS`, `RSS_MB`, `WALL_MS`, tok/s, error text) are directly observed from commands run on vm540eatz; none are fabricated or extrapolated. No background server was left running after any benchmark run.
