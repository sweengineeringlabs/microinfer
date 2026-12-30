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

## Context Diagram

```mermaid
flowchart LR
    Client(["HTTP / gRPC / FFI / CLI Client"]) -->|"OpenAI API, /v1/embeddings, mictl"| MI["microinfer"]
    MI -->|"ModelEngine / Tokenizer"| LM(["llmodel"])
    MI -->|"pool_hidden_states / L2Normalize"| JE(["justembed"])
    MI -->|"inspect GGUF (mictl)"| GW(["gguf"])
```

## Component Diagram

```mermaid
flowchart TD
    Client(["Client (HTTP / gRPC / FFI)"]) --> Ingress["runtime/handler + axum-spi / gateway-ffi"]
    Ingress --> Throttle["throttle/tokio-spi & prefix_cache/lru-spi"]
    Throttle --> Gen["generation/local-spi (Generator)"]
    Gen --> Model["model/rust-spi (SpiInferenceModel)"]
    Model -->|"ModelEngine"| LLModel(["llmodel"])
    Model -->|"Embedding"| JustEmbed(["justembed"])
    Ingress -->|"mictl inspect"| GGUF(["gguf"])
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

### Request Admission, Prefix Reuse & Token Streaming Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Client as HTTP/gRPC/FFI Client
    participant GW as Gateway & Throttle (axum-spi / tokio-spi)
    participant Gen as Generator (local-spi)
    participant PC as SpiPrefixCache (lru-spi)
    participant LM as llmodel (ModelEngine Actor)

    Note over GW,LM: Model Load (Startup)
    GW->>LM: load_model(source, config)
    LM-->>GW: ready (ModelEngine + vocab/context bounds)

    Note over Client,LM: Chat / Completion Request
    Client->>GW: POST /v1/chat/completions
    GW->>GW: acquire [throttle.semaphore]
    GW->>Gen: generate_turn_stream(messages, max_tokens)
    Gen->>LM: encode(conversation) -> tokens [0..prompt_len]
    Gen->>LM: create_session(1) -> SessionHandle
    Gen->>PC: take_longest_prefix(&tokens)
    alt Prefix Cache Hit (0 < lcp < prompt_len)
        PC-->>Gen: (entry_tokens, PrefixHandle)
        Gen->>LM: restore_prefix(session, handle)
        opt Diverged Suffix (lcp < restored_len)
            Gen->>LM: truncate_session(session, lcp)
        end
    else Cache Miss
        PC-->>Gen: None (reuse_start = 0)
    end
    Gen->>LM: forward_logits_into(session, &tokens[reuse_start..])
    loop Decode Step (bounded by effective_max_seq_len)
        Gen->>Gen: sample_with_constraint(SamplingBuffer)
        Gen-->>Client: SSE token chunk
        Gen->>LM: forward_logits_into(session, &[next_token])
    end
    Gen->>LM: snapshot_prefix(session) -> PrefixHandle
    Gen->>PC: store(tokens, entry) (FIFO pop_front if at capacity)
    Gen->>LM: close_session(session)
```

### Context Window & Prefix Cache Budget

```mermaid
flowchart LR
    Full["effective_max_seq_len = min(context_len_override, max_seq_len)"]
    Full --> Reused["Reused Prefix [0..reuse_start] (skips prefill, occupies KV)"]
    Full --> NewIn["New Prompt Tail [reuse_start..prompt_len]"]
    Full --> GenOut["Decoded Tokens [prompt_len..end]"]
```

- **Exact Token-ID Matching:** `SpiPrefixCache` matches leading token IDs (no embeddings/RAG inside the cache) and evicts oldest entries FIFO when `guard.len() >= capacity` (reusing evicted `Vec<u32>` buffers).
- **Disk-Backed `mmap` Default vs. `tmpfs` (`/tmp`) Staging:** See [ADR-0001](adr/0001-model-mmap-backing-strategy.md) (`storage-mmap-spi` details live in `workload-engine`).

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
