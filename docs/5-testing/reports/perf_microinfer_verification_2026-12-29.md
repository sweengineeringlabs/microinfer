# `microinfer` `v0.5.25` Verification Benchmark Report

- **Date:** `2026-12-29`
- **Commit / Tag:** `v0.5.25` (`llmodel v0.29.16`, `justembed v0.2.12`, `transformer v0.5.15`, `llmtensor v0.28.12`, `math2lm v0.10.9`, `workload-engine v0.28.8`)
- **Host:** `vm540eatz` (`102.209.119.173`, Intel Xeon Gold 6330, 12 vCPUs)
- **Model:** `/home/archcode/models/qwen3.5-2b-en-q8_0.gguf`
- **Commands:**
```bash
inf serve --model ~/models/qwen3.5-2b-en-q8_0.gguf --port 8089
inf bench --url http://127.0.0.1:8089
```

## Results

| Metric | Value |
|---|---:|
| `total` requests | `124` |
| `failed` | `0` |
| `best_concurrency` | `8` |
| `peak_rps` | **`22549.8`** |
| `p99_ms` | **`9.8`** |
| Derived `max_concurrent` | `8` |
