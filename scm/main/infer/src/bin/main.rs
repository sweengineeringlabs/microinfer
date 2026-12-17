//! # inference-bin
//!
//! Architectural contract implementation for `inference-bin`.

fn main() -> anyhow::Result<()> {
    inference_runtime_handler::RuntimeHandler::run_with_env(
        std::env::var("INFER_BENCH_WORKLOAD").ok(),
        std::env::var("INFER_LORA_ADAPTERS").ok(),
    )
}
