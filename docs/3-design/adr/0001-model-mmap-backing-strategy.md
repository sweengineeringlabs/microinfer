# ADR-0001: Model `mmap` Backing Strategy (Disk Page Cache Default vs. `tmpfs` Staging)

## Status

Accepted

## Date

2026-12-30

## Context

On Linux hosts running CPU inference (`microinfer` / `inf serve`), `.gguf` model weights (`1.6 GB`–`60+ GB`) are accessed via zero-copy `mmap` (`gguf-mmap-spi` → `workload-engine` `storage-mmap-spi`). Depending on where the `.gguf` file resides, the Linux kernel backs those `mmap` pages differently:

- **Disk-backed (`buff/cache`):** Pages are faulted lazily from NVMe/SSD into the kernel page cache. They are **reclaimable** by the kernel under memory pressure and require zero upfront file copy.
- **`tmpfs`-backed (`/tmp`, shown in `shared`):** Pages live purely in System RAM with no disk backing. They are **non-reclaimable** until the file is deleted; leaving a 30 GB `.gguf` in `/tmp` permanently pins 30 GB of System RAM even when no inference process is running, which can push the host into swap (`si`/`so`) and severely degrade CPU throughput.

Because `microinfer` previously had no deliberate, configurable distinction between disk-backed `mmap` and `tmpfs` (`/tmp`) staging, accidental placement of large models in `/tmp` caused 30 GiB of pinned `shared` RAM consumption on `vm540eatz`.

## Decision

1. **Default Strategy = Disk-Backed `mmap` (Reclaimable OS Page Cache).** `microinfer` resolves and maps model files directly from persistent disk storage (`buff/cache`) by default, with zero copy to `/tmp` (`tmpfs`).
2. **Explicit Opt-In for `tmpfs` Staging.** Staging a model to `tmpfs` (`/tmp`) must be an explicit, deliberate configuration choice (never implicit), reserved only for dedicated hosts where `Total RAM >= Model Size + KV Cache + OS Headroom` and guaranteed non-evictable RAM residency is required.
3. **Prefer `MapAdvice` Over `tmpfs` Duplication.** When warm-in-RAM behaviour is desired on disk-backed models, pass `MapAdvice` (`Sequential` / `HugePages`) through `gguf` → `workload-engine` rather than duplicating files into `tmpfs`.

## Comparison

| Aspect | Disk-Backed `mmap` (Default) | `tmpfs` (`/tmp`) Staging (Opt-In) |
|--------|------------------------------|-----------------------------------|
| Kernel RAM accounting | `buff/cache` (reclaimable) | `shared` (non-reclaimable until deleted) |
| Startup copy overhead | `0 s` (instant `mmap`) | Full file copy (`cp`) before load |
| OOM / swap risk on shared hosts | Low (OS can reclaim cold pages) | High (pinned RAM + KV cache can trigger swap thrashing) |
| Disk re-fault risk under contention | Possible if RAM is oversubscribed | None (unless swapped out) |
| Cleanup required on crash/stop | None | Must unlink `/tmp` file or RAM stays pinned |

## Rationale

1. **Zero Surprise RAM Pinning** - Disk-backed `mmap` gives the same zero-copy `System RAM -> L3 -> L2 -> L1 -> CPU Registers` hot path as `tmpfs` whenever RAM is available, without permanently locking `shared` RAM after `inf serve` stops.
2. **Swap Avoidance** - Keeping `Swap` at `0 B` used is critical for CPU inference throughput; avoiding non-reclaimable `tmpfs` consumption preserves headroom for KV cache and concurrent requests.
3. **SRP Preservation** - Placement policy stays in `microinfer`, while `workload-engine` (`storage-mmap-spi`) remains a format-agnostic `mmap` substrate.

## Consequences

### Positive
- Safe default across both constrained/shared VMs and dedicated inference servers.
- Instant model open (`mmap` without upfront `/tmp` copy).

### Negative
- On heavily oversubscribed hosts, cold weight pages may be evicted from `buff/cache` and re-faulted from disk.

### Mitigations
- Monitor `free -h` (`available`, `shared`, `Swap`) in [Operations Runbook](../../6-operations/runbook.md) before enabling `tmpfs` staging.
- Pass `MmapStrategy::PageCache` (default) or `MmapStrategy::Tmpfs` from `microinfer` runtime config (`[model].backing`) down to `workload-engine` (`storage-api` / `storage-mmap-spi`) so `tmpfs` staging is always intentional and automatically unlinked on drop.

## Alternatives Considered

### Default to `/tmp` (`tmpfs`) Staging
Rejected because it pins non-reclaimable RAM across restarts, doubles startup latency with an upfront copy, and caused 30 GiB RAM exhaustion on `vm540eatz`.

### Heap `std::fs::read()` into `Vec<u8>`
Rejected because it allocates non-reclaimable anonymous heap memory (`RSS`) and duplicates pages if the file is also in page cache or `tmpfs`.

## Related

- [`microinfer` Architecture](../architecture.md)
- [`workload-engine` ADR-0003: Format-Agnostic `storage/` `mmap` Boundary](../../../../workload-engine/docs/3-design/adr/0003-storage-mmap-backing-and-advice-boundary.md)
- [Operations Runbook](../../6-operations/runbook.md)
