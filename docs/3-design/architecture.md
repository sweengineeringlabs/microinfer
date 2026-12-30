# SWE Labs Inference Stack & Hardware Execution Architecture

This document describes the end-to-end architecture of the `microinfer` inference runtime, the underlying SWE Labs crate stack, and how model weights and activations move through system memory and CPU caches during load and inference.

---

## 1. Layered Stack Architecture (SRP Boundaries)

Each repository owns a single responsibility in the stack:

| Layer | Repository | Version | Responsibility |
| :--- | :--- | :--- | :--- |
| **Runtime & Serving** | `microinfer` | `v0.5.35` | HTTP/gRPC server (`inf serve`), request throttling (`[throttle.semaphore]`), prefix caching, generation orchestration, `inf bench` |
| **Embeddings** | `justembed` | `v0.2.22` | Embedding lookup, pooling (`mean`, `cls`, `max`), L2 normalization, gRPC embedding service (`swe-ml-embedding`) |
| **Model & Tokenizer** | `llmodel` | `v0.29.26` | Model loading (`SpiModelEngineSvc`), architecture graph assembly (`qwen35`, `qwen4_exp`, `nemotron_h_moe`, `llama`, `gemma3`, `gemma4`, `mixtral`, `bert`, `nomic_bert`, `gpt2`, `falcon`), `KVCache` / `DeltaNetState` lifecycle, `forward_logits` / `forward_hidden_states`, tokenization |
| **Transformer Blocks** | `transformer` | `v0.5.23` | Neural building blocks: `MultiHeadAttention` (with `fused_qkv` + `output_gate`), `FeedForward` (`fused_gate_up`, `SwiGLU`, `GeGLU`), `Qwen35DeltaNetLayer`, `RMSNorm`, `LayerNorm`, `RoPE`, `MoE` |
| **Tensor Operations** | `llmtensor` | `v0.28.20` | `TensorOps`, `Linear` (including 4x/8x repacking), `Dequantization` (`Q4_0..Q8_K`), `Quantization`, `Arithmetic`, `Shape`, thread-local scratch buffer reuse |
| **SIMD Math Kernels** | `math2lm` | `v0.10.13` | AVX2 / AVX-512VL+VNNI quantized & F32 kernels (`Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_1`, `Q6_K`, `Q8_0`, `Q8_K`, `DeltaNetScan`, `Mamba2Scan`, `RMSNorm`, `Softmax`, `SiLU`, `GeLU`, `RoPE`) |
| **Parallelism Substrate** | `workload-engine` | `v0.28.10` | Hardware calibration, measured wake-cost serial/parallel routing, `SpinPool` (`Static`, `DynamicChunking`, `WorkerDeque`, `Adaptive`), `core_headroom`, `0.000%` idle CPU parking |
| **Model Storage & Hub** | `gguf` / `llmweights` | `v0.2.7` / `v0.18.6` | Zero-copy `mmap` GGUF reader/writer (`gguf-mmap-spi`), Hugging Face Hub & SafeTensors loaders |

---

## 2. End-to-End Inference Data Flow

```mermaid
flowchart TD
    Client["Client Request (HTTP / gRPC)"] --> MI["microinfer (inf serve): Throttle + Prefix Cache + Generation Loop"]
    MI --> LM["llmodel (SpiModelEngineSvc): Embedding + 24/N Layers + KVCache/DeltaNetState + lm_head"]
    MI --> JE["justembed (swe-ml-embedding): Pooling + L2Normalize"]
    LM --> TR["transformer: MultiHeadAttention (fused_qkv+gate) / Qwen35DeltaNetLayer / FeedForward (fused_gate_up)"]
    TR --> LT["llmtensor: Linear (repacked 4x/8x / Q8_0..Q4_0) + TensorOps + Scratch Reuse"]
    LT --> WE["workload-engine (SpinPool): Serial vs Parallel + Adaptive / WorkerDeque / DynamicChunking"]
    WE --> M2["math2lm: AVX2 / AVX-512 SIMD Kernels across Worker Threads"]
    M2 --> HW["System RAM (mmap + repacked weights) -> L3 -> L2 -> L1 -> CPU Registers"]
```

---

## 3. Model Load & Hardware Memory Hierarchy

### A. Before Load (Disk)
- `.gguf` weights reside on SSD/NVMe storage (e.g., `/home/archcode/models/*.gguf`).

### B. On `load_model` (Disk → System RAM)
1. **Zero-copy `mmap` (`gguf-mmap-spi`):** Maps `.gguf` weight tensors into virtual memory; touched pages are faulted into **Linux page cache (`buff/cache` in System RAM)**.
2. **Weight fusion & repacking (`GateUpFuser`, `QkvFuser`, `try_repack_8x`/`4x`):** Fused projections (`gate_proj + up_proj`, `q_proj + k_proj + v_proj + output_gate`) and cache-tiled repacked weights are materialized in **process RAM (`used`)**.
3. **State allocation:** `KVCache` and `DeltaNetState` buffers are allocated in **process RAM (`used`)**.

### C. During Inference (`System RAM → L3 → L2 → L1 → CPU Registers`)
Because active model weights (`1.6 GB`–`60+ GB`) exceed CPU cache capacity (`KB`–tens of `MB`), weights **live in System RAM** and are streamed per token through the hardware cache hierarchy:

1. **`microinfer`** receives the prompt and drives token generation.
2. **`llmodel`** executes `token_embedding` → layers → `RMSNorm` → `lm_head` → sampling.
3. **`transformer`** executes fused attention/FFN/DeltaNet blocks with minimal barriers.
4. **`llmtensor`** dispatches `Linear` and tensor operations with thread-local scratch reuse.
5. **`workload-engine`** (`SpinPool`) routes small ops serially or fans out chunks across worker threads (`Static`, `DynamicChunking`, `WorkerDeque`, or `Adaptive`, optionally reserving `core_headroom` to avoid OS preemption stalls).
6. **`math2lm`** workers stream weight tiles and activations from **`System RAM → L3 → L2 → L1 → AVX2/AVX-512 CPU Registers`**, compute dot products/matmuls/scans, and write outputs back through cache to **System RAM** for the next layer.

### D. Operational Memory Notes (`tmpfs` & `swap`)
- **Linux disk page cache (`buff/cache`)** is reclaimable on demand if processes need RAM.
- **`tmpfs` (`/tmp`, shown in `shared`)** has no disk backing and pins real System RAM until files are removed.
- **Swap:** If total active RAM (`processes + tmpfs + page cache`) exhausts physical RAM, `mmap` weight eviction or swap paging (`si`/`so`) will severely degrade CPU inference throughput.
