# `microinfer` Architecture

## Overview

`microinfer` (`v0.5.35`) is the HTTP/gRPC/FFI serving runtime, CLI (`inf`, `mictl`), concurrency throttle, and prefix-cache orchestrator for the SWE Labs inference stack. Per Single Responsibility Principle (SRP), this document covers `microinfer`'s own serving/orchestration layers and delegates internal design of compute, tensor, model, and storage crates to their respective domain architectures via [Integration Points](#integration-points).

## Stakeholders & Concerns

> Per ISO/IEC/IEEE 4210:2022

| Stakeholder | Concerns |
|-------------|----------|
| Runtime / API consumers (`inf serve`, HTTP/gRPC/FFI clients) | Low-latency token generation, OpenAI API compatibility, predictable concurrency throttling, zero OOM/swap thrashing |
| `microinfer` maintainers | Clean serving/orchestration boundary, prefix-cache hit rate, zero duplicate model-weight buffers |
| Infrastructure / SRE operators | RAM vs. `tmpfs` (`/tmp`) vs. swap budgeting, CPU headroom under shared-host contention |

## Component Diagram

```mermaid
flowchart TD
    Client["Client (HTTP / gRPC / FFI)"] --> Ingress["runtime/handler + axum-spi / gateway-ffi"]
    Ingress --> Throttle["Throttle Semaphore & Prefix Cache (lru-spi)"]
    Throttle --> Runtime["model/core/rust-spi (Model Runtime Orchestrator)"]
    Runtime -->|"ModelEngine"| LLModel["llmodel (Model & Tokenizer)"]
    Runtime -->|"Embedding"| JustEmbed["justembed (Embeddings)"]
    Runtime -->|"Direct inspect (mictl)"| GGUF["gguf (GGUF Reader/Writer)"]
    LLModel -->|"Compute / Storage"| Stack["transformer -> llmtensor -> math2lm -> workload-engine"]
    GGUF -->|"Zero-copy mmap"| Storage["workload-engine (storage-mmap-spi)"]
    Storage --> Kernel["Linux Page Cache (buff/cache) / System RAM -> L3 -> L2 -> L1 -> Registers"]
```

## Layer Responsibilities

### Binary & CLI (`runtime/bin`: `inf`, `mictl`)

**Purpose:** Server entrypoint, benchmarking CLI (`inf bench`), and model inspection/management CLI (`mictl`).

**Contains:**
- `inf serve` HTTP/gRPC server bootstrap and runtime configuration
- `inf bench` end-to-end throughput/latency harness
- `mictl` GGUF inspection and local model utilities

**Dependencies:** `runtime/handler`, `gguf`, `llmweights`, `workload-engine`

### Gateway & Transport (`runtime/handler`, `axum-spi`, `runtime/gateway/ffi`)

**Purpose:** Protocol ingress, request validation, SSE streaming, and embedded FFI entry points.

**Contains:**
- OpenAI-compatible REST routes (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/health`)
- `[throttle.semaphore]` concurrency admission control
- Prefix cache (`lru-spi`) lookup and eviction

**Dependencies:** `model/core/rust-spi`, `llmodel`, `justembed`

### Model Runtime Orchestrator (`model/core/rust-spi`)

**Purpose:** Model lifecycle coordination, generation loop, and backend dispatch across text generation and embeddings.

**Contains:**
- Model loading coordination (`ModelSourceKind`: GGUF, SafeTensors, HF Hub)
- Token streaming generation loop and sampling dispatch

**Dependencies:** `llmodel`, `justembed`, `llmweights`, `gguf`

## Data Flow

### Model Load & Inference Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Client as HTTP/gRPC Client
    participant MI as microinfer (axum-spi / rust-spi)
    participant LM as llmodel
    participant GW as gguf / llmweights
    participant WE as workload-engine (storage-mmap-spi)
    participant OS as Linux Kernel / CPU

    Note over MI,OS: Model Load (Startup / First Request)
    MI->>LM: load_model(path, config)
    LM->>GW: open archive / resolve tensors
    GW->>WE: map_file(path, MapAdvice)
    WE->>OS: mmap(PROT_READ) -> virtual range
    OS-->>MI: ready (weights backed by reclaimable page cache)

    Note over Client,OS: Token Generation Request
    Client->>MI: POST /v1/chat/completions
    MI->>MI: acquire [throttle.semaphore] + check prefix cache
    loop Per Generated Token
        MI->>LM: forward_logits(tokens, kv_state)
        LM->>OS: fault/read weight tiles (System RAM -> L3 -> L2 -> L1 -> Registers)
        LM-->>MI: next token logits
        MI-->>Client: SSE token chunk
    end
```

### Memory Hierarchy Budget

```mermaid
flowchart LR
    Disk[".gguf on Disk"] -->|"mmap (default, reclaimable)"| PageCache["Linux Page Cache (buff/cache)"]
    PageCache -->|"lazy 4 KB page faults (zero Vec copy)"| RAM["System RAM (Process + KV Cache)"]
    RAM -->|"per-token tile streaming"| L3["L3 Cache"] --> L2["L2 Cache"] --> L1["L1 Cache"] --> Regs["CPU Registers (AVX2 / AVX-512)"]
```

Active model weights (`1.6 GB`–`60+ GB`) exceed CPU cache capacity (`KB`–tens of `MB`), so weights remain in **System RAM** and stream through `L3 -> L2 -> L1 -> CPU Registers` per token.

## Design Decisions

- **Disk-Backed `mmap` Default vs. `tmpfs` (`/tmp`) Staging:** See [ADR-0001](adr/0001-model-mmap-backing-strategy.md). Disk-backed `mmap` uses reclaimable `buff/cache`, whereas placing models in `/tmp` (`tmpfs`) pins non-reclaimable System RAM and risks OOM/swap thrashing (`si`/`so`).
- **Throttle & Prefix Caching:** `[throttle.semaphore]` bounds concurrent decode memory (KV cache), while `lru-spi` reuses prompt prefixes across requests.

## Integration Points

Each downstream crate owns its own internal design; `microinfer` integrates strictly at these documented boundaries:

| System / Boundary | Integration | Owner Architecture |
|-------------------|-------------|--------------------|
| **`microinfer` ↔ `justembed`** | `swe-ml-embedding` (`pool_mean`, `pool_cls`, `pool_max`, `l2_normalize`) | [`justembed` architecture](https://github.com/sweengineeringlabs/justembed/blob/main/docs/3-design/architecture.md) |
| **`microinfer` ↔ `llmodel`** | `ModelEngine` (`SpiModelEngineSvc`: `load_model`, `forward_logits`, `KVCache`) | [`llmodel` architecture](https://github.com/sweengineeringlabs/llmodel/blob/main/docs/3-design/architecture.md) |
| **`llmodel` ↔ `llmweights`** | `hf-hub-spi`, `edge-http-spi`, `safetensors-spi` | [`llmweights` architecture](https://github.com/sweengineeringlabs/llmweights/blob/main/docs/3-design/architecture.md) |
| **`llmodel` / `mictl` ↔ `gguf`** | `gguf-api`, `gguf-mmap-spi`, `gguf-handler` | [`gguf` architecture](https://github.com/sweengineeringlabs/gguf/blob/main/docs/3-design/architecture.md) |
| **`llmodel` ↔ `transformer`** | Layer blocks (`MultiHeadAttention`, `FeedForward`, `Qwen35DeltaNetLayer`, `MoE`) | [`transformer` architecture](https://github.com/sweengineeringlabs/transformer/blob/main/docs/3-design/architecture.md) |
| **`transformer` ↔ `llmtensor`** | `TensorOps`, `Linear`, `Dequantization` | [`llmtensor` architecture](https://github.com/sweengineeringlabs/llmtensor/blob/main/docs/3-design/architecture.md) |
| **`llmtensor` / `transformer` ↔ `math2lm`** | `QuantKernel`, `DeltaNetScan`, `Mamba2Scan`, `RMSNorm`, `Softmax`, `RoPE` | [`math2lm` architecture](https://github.com/sweengineeringlabs/math2lm/blob/main/docs/3-design/architecture.md) |
| **Compute & Storage ↔ `workload-engine`** | `WorkloadExecutor` (`SpinPool`) & `Storage` (`storage-mmap-spi`) | [`workload-engine` architecture](https://github.com/sweengineeringlabs/workload-engine/blob/main/docs/3-design/architecture.md) |

## See Also

- [ADR-0001: Model `mmap` Backing Strategy](adr/0001-model-mmap-backing-strategy.md)
- [README](../README.md)
- [LLM Framework Design](../llm_framework_design.md)
- [Operations Runbook](../6-operations/runbook.md)
