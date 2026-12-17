//! # inference-cli
//!
//! Binary entry point for the `llmc` developer CLI.

fn main() -> anyhow::Result<()> {
    inference_runtime_handler::RuntimeHandler::run_cli_with_env::<inference_cli_core::Cli>(
        std::env::var("INFER_BENCH_WORKLOAD").ok(),
        std::env::var("INFER_LORA_ADAPTERS").ok(),
    )
}
