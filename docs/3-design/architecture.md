# `microinfer` & SWE Labs Inference Stack Architecture

## Overview

End-to-end architecture of `microinfer` (`v0.5.35`) and the underlying SWE Labs inference stack, covering crate-level Single Responsibility Principle (SRP) boundaries, model loading, and how weights and activations move through **`System RAM -> L3 -> L2 -> L1 -> CPU Registers`** during inference.

## Stakeholders & Concerns

> Per ISO/IEC/IEEE 42010:2022

| Stakeholder | Concerns |
|-------------|----------|
| Runtime / API consumers (`inf serve`, HTTP/gRPC clients) | Low-latency token generation, predictable concurrency throttling, zero OOM/swap thrashing |
| Stack maintainers (`microinfer`, `llmodel`, `transformer`, `llmtensor`, `math2lm`, `workload-engine`) | Strict SRP boundaries, zero-copy `mmap` loading, minimal barrier overhead, SIMD/cache-tile efficiency |
| Infrastructure / SRE operators | RAM vs. `tmpfs` vs. `swap` budgeting, CPU headroom under shared-host contention |

## Component Diagram

```mermaid
flowchart TD
    Client["Client Request (HTTP / gRPC)"] --> MI["microinfer (v0.5.35): inf serve + Throttle + Prefix Cache + Generation Loop"]
    MI --> LM["llmodel (v0.29.26): SpiModelEngineSvc + Embedding + KVCache/DeltaNetState + lm_head"]
    MI --> JE["justembed (v0.2.22): Embedding Pooling (mean/cls/max) + L2Normalize"]
    LM --> TR["transformer (v0.5.23): MultiHeadAttention (fused_qkv+gate) / Qwen35DeltaNetLayer / FeedForward (fused_gate_up)"]
    TR --> LT["llmtensor (v0.28.20): Linear (4x/8x repacked / Q8_0..Q4_0) + Dequantization + Scratch Reuse"]
    LT --> WE["workload-engine (v0.28.10): SpinPool (Static / DynamicChunking / WorkerDeque / Adaptive) + core_headroom"]
    WE --> M2["math2lm (v0.10.13): AVX2 / AVX-512VL+VNNI SIMD Kernels"]
    M2 --> HW["System RAM (mmap + repacked weights) -> L3 -> L2 -> L1 -> CPU Registers"]
    LM --> GW["gguf (v0.2.7) / llmweights (v0.18.6): Zero-Copy mmap Reader + HF Hub / SafeTensors"]
```

## Layer Responsibilities

### Runtime & Serving (`microinfer` `v0.5.35`)

**Purpose:** HTTP/gRPC serving, concurrency throttling, prefix caching, and generation orchestration.

**Contains:**
- `inf serve` HTTP/gRPC endpoints and generation loop
- `[throttle.semaphore]` concurrency control and `inf bench` profiler
- Prefix cache (`lru-spi`) and runtime handlers

**Dependencies:** `llmodel`, `justembed`, `llmtensor`, `gguf`, `llmweights`, `workload-engine`

### Embeddings (`justembed` `v0.2.22`)

**Purpose:** Embedding lookup, sequence pooling, and vector normalization.

**Contains:**
- Token embedding lookup, `pool_mean` / `pool_cls` / `pool_max`, and `l2_normalize` (`swe-ml-embedding`)
- Standalone gRPC embedding daemon (`swe-embedding-systemd`)

**Dependencies:** `llmodel`, `math2lm`, `transformer`, `gguf`, `workload-engine`

### Model & Tokenizer (`llmodel` `v0.29.26`)

**Purpose:** Model lifecycle, architecture assembly, KV/DeltaNet state, and tokenization.

**Contains:**
- `SpiModelEngineSvc`, `forward_logits`, `forward_hidden_states`, `KVCache` / `DeltaNetState`
- Architectures: `qwen35`, `qwen4_exp`, `nemotron_h_moe`, `llama`, `gemma3`, `gemma4`, `mixtral`, `bert`, `nomic_bert`, `gpt2`, `falcon`
- Weight fusion orchestration (`GateUpFuser`, `QkvFuser`) and tokenizers (`hf-spi`, `bpe-spi`)

**Dependencies:** `transformer`, `llmtensor`, `math2lm`, `gguf`, `llmweights`, `workload-engine`

### Transformer Blocks (`transformer` `v0.5.23`)

**Purpose:** Reusable neural network layers and block graphs.

**Contains:**
- `MultiHeadAttention` (including `fused_qkv` + `output_gate` fusion), `FeedForward` (`fused_gate_up`, `SwiGLU`, `GeGLU`)
- `Qwen35DeltaNetLayer` (zero-alloc decode scratch), `MoE`, `RMSNorm`, `LayerNorm`, `RoPE`

**Dependencies:** `llmtensor`, `math2lm`, `workload-engine`

### Tensor Operations (`llmtensor` `v0.28.20`)

**Purpose:** Tensor representations, quantized/F32 linear layers, and dequantization dispatch.

**Contains:**
- `Linear` (including 4x/8x cache-tiled repacking), `Dequantization` (`Q4_0..Q8_K`), `Quantization`, `Arithmetic`, `Shape`

**Dependencies:** `math2lm`, `workload-engine`

### SIMD Math Kernels (`math2lm` `v0.10.13`)

**Purpose:** Hardware-accelerated AVX2 / AVX-512VL+VNNI compute primitives.

**Contains:**
- Quantized matmul/GEMV (`Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_1`, `Q6_K`, `Q8_0`, `Q8_K`), `DeltaNetScan`, `Mamba2Scan`, `RMSNorm`, `Softmax`, `SiLU`, `GeLU`, `RoPE`, `L2Norm`

**Dependencies:** `workload-engine`

### Parallelism Substrate (`workload-engine` `v0.28.10`)

**Purpose:** Hardware calibration, serial-vs-parallel cost routing, and zero-idle-CPU thread pool.

**Contains:**
- `StdWorkloadExecutorSvc` + `SpinPool` (`Static`, `DynamicChunking`, `WorkerDeque`, `Adaptive`), `core_headroom` reservation, `0.000%` idle CPU parking

**Dependencies:** Standard library (`std`)

### Model Storage & Hub (`gguf` `v0.2.7` / `llmweights` `v0.18.6`)

**Purpose:** Zero-copy `mmap` GGUF I/O and Hugging Face / SafeTensors weight loading.

**Dependencies:** `workload-engine` (for `gguf` / `llmweights` -> `gguf`)

## Data Flow

### Model Load (Disk -> System RAM)

```text
┌──────────────┐    mmap     ┌─────────────────────────┐    fuse/repack    ┌────────────────────────┐
│ .gguf (Disk) │ ──────────▶ │ Linux Page Cache (RAM)  │ ────────────────▶ │ Process RAM (used)     │
└──────────────┘             │ buff/cache (reclaimable)│                   │ fused/repacked + KV    │
                             └─────────────────────────┘                   └────────────────────────┘
```

### Inference Execution (`System RAM -> L3 -> L2 -> L1 -> CPU Registers`)

```text
┌────────────┐   ┌─────────┐   ┌─────────────┐   ┌───────────┐   ┌─────────────────┐   ┌─────────┐
│ microinfer │──▶│ llmodel │──▶│ transformer │──▶│ llmtensor │──▶│ workload-engine │──▶│ math2lm │
└────────────┘   └─────────┘   └─────────────┘   └───────────┘   └─────────────────┘   └────┬────┘
                                                                                             │
                                 ┌───────────────────────────────────────────────────────────┘
                                 ▼
                  ┌────────────────────────────┐    ┌────┐    ┌────┐    ┌────┐    ┌───────────────┐
                  │ System RAM (mmap/repacked) │───▶│ L3 │───▶│ L2 │───▶│ L1 │───▶│ CPU Registers │
                  └────────────────────────────┘    └────┘    └────┘    └────┘    └───────────────┘
```

Because active model weights (`1.6 GB`–`60+ GB`) exceed CPU cache capacity (`KB`–tens of `MB`), weights remain resident in **System RAM** and each token streams weight tiles through **L3 -> L2 -> L1 -> AVX2/AVX-512 CPU registers**, writing layer outputs back to System RAM for the next layer.

## Design Decisions

- **Reclaimable Page Cache vs. `tmpfs` vs. Swap:** Linux disk page cache (`buff/cache`) is reclaimable on demand; `tmpfs` (`/tmp`, shown in `shared`) has no disk backing and consumes real System RAM until deleted. Exhausting physical RAM triggers `mmap` eviction or swap paging (`si`/`so`), which severely degrades CPU inference speed.
- **Configurable `SpinPool` Scheduling (`workload-engine#63`, `#64`):** `DynamicChunking` minimizes setup cost on `< 15 us` ops, `WorkerDeque` absorbs host preemption/skew, `Adaptive` switches per dispatch, and `core_headroom` reserves cores for OS/background load.

## Integration Points

| System / Boundary | Integration | Notes |
|-------------------|-------------|-------|
| **HTTP/REST Clients ↔ `microinfer`** | OpenAI-compatible Axum ingress (`axum-spi`) | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/health`; gated by `[throttle.semaphore]` |
| **gRPC / FFI Consumers ↔ `microinfer`** | Native gateway (`runtime/gateway/ffi`) | Direct embedded/FFI and gRPC runtime entry points |
| **`microinfer` ↔ [`justembed`](https://github.com/sweengineeringlabs/justembed/blob/main/docs/3-design/architecture.md)** | `swe-ml-embedding` | Token embedding lookup, pooling (`mean`, `cls`, `max`), and `l2_normalize` |
| **`microinfer` ↔ [`llmodel`](https://github.com/sweengineeringlabs/llmodel/blob/main/docs/3-design/architecture.md)** | `ModelEngine` (`SpiModelEngineSvc`) | `load_model`, `forward_logits`, `forward_hidden_states`, session & `KVCache` management |
| **`llmodel` ↔ [`llmweights`](https://github.com/sweengineeringlabs/llmweights/blob/main/docs/3-design/architecture.md) / HF Hub** | `hf-hub-spi` / `edge-http-spi` / `safetensors-spi` | Remote model/tokenizer resolution and local SafeTensors/GGUF loading |
| **`llmodel` ↔ [`gguf`](https://github.com/sweengineeringlabs/gguf/blob/main/docs/3-design/architecture.md)** | `gguf-mmap-spi` | Zero-copy `mmap` weight reading without duplicate heap buffers |
| **`llmodel` ↔ [`transformer`](https://github.com/sweengineeringlabs/transformer/blob/main/docs/3-design/architecture.md)** | `MultiHeadAttention`, `FeedForward`, `Qwen35DeltaNetLayer`, `MoE` | Graph assembly plus `GateUpFuser` / `QkvFuser` (`output_gate` fused) |
| **`transformer` ↔ [`llmtensor`](https://github.com/sweengineeringlabs/llmtensor/blob/main/docs/3-design/architecture.md)** | `TensorOps`, `Linear`, `Dequantization` | Zero-alloc thread-local scratch reuse and 4x/8x weight repacking |
| **`llmtensor` / `transformer` ↔ [`math2lm`](https://github.com/sweengineeringlabs/math2lm/blob/main/docs/3-design/architecture.md)** | `QuantKernel`, `DeltaNetScan`, `Mamba2Scan`, `RMSNorm`, `Softmax`, `RoPE` | AVX2 / AVX-512VL+VNNI SIMD kernels across `Q4_0..Q8_K` and `F32` |
| **All Compute Crates ↔ [`workload-engine`](https://github.com/sweengineeringlabs/workload-engine/blob/main/docs/3-design/architecture.md)** | `WorkloadExecutor` (`StdWorkloadExecutorSvc` / `SpinPool`) | Wake-cost serial/parallel routing (`Static`, `DynamicChunking`, `WorkerDeque`, `Adaptive`), `WORKLOAD_CORE_HEADROOM`, `0.000%` idle CPU |
| **Inference Engine ↔ Linux Kernel / CPU** | `mmap` page cache, `tmpfs` (`/tmp`), `/swap.img`, `L3 -> L2 -> L1 -> Registers` | Reclaimable `buff/cache` vs. pinned `tmpfs`; keep `Swap` at `0B` used for peak CPU throughput |

## See Also

- [README](../README.md)
- [LLM Framework Design](../llm_framework_design.md)
- [workload-engine v0.28.7–v0.28.9 Verification Report](../../../workload-engine/scm/main/workload/sync/docs/5-testing/report/perf_v0.28.7_verification_2026-12-29.md)
