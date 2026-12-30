# microinfer

Pure-Rust OpenAI-compatible HTTP/gRPC/FFI inference runtime (`inf`, `mictl`) with concurrency throttling, `SpiPrefixCache` reuse, and streaming generation over `llmodel` and `justembed`.

## Overview

| WHAT | WHY | WHO |
|---|---|---|
| Serving runtime, `Generator`, `SpiPrefixCache`, and `inf` / `mictl` CLIs (`scm/main`) | Low-latency CPU inference (`~20–42 tok/s`), zero-alloc decode hot paths, and bounded KV memory | Runtime / API consumers and platform operators |
| [System Architecture](docs/3-design/architecture.md) | Strict SRP boundary across `llmodel`, `justembed`, and `gguf` via Integration Points | Systems & architecture engineers |

## Context Diagram

![microinfer Context Diagram](docs/3-design/context-diagram.svg)

## HOW

- **Documentation:** see [Documentation Overview](docs/README.md) and [System Architecture](docs/3-design/architecture.md).
- **Build & test:**
  ```bash
  cargo test --manifest-path scm/main/Cargo.toml --workspace
  cargo build --release --manifest-path scm/main/Cargo.toml --bin inf
  ```
- **Run server:**
  ```bash
  inf serve --model /path/to/model.gguf --port 8080
  ```
