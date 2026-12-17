pub fn run_inf() -> anyhow::Result<()> {
    microinfer_serve_handler::RuntimeHandler::run_with_env(
        std::env::var("INFER_BENCH_WORKLOAD").ok(),
        std::env::var("INFER_LORA_ADAPTERS").ok(),
    )
}

#[allow(dead_code)]
pub fn run_mictl() -> anyhow::Result<()> {
    microinfer_serve_handler::RuntimeHandler::run_cli_with_env::<microinfer_serve_spi::Cli>(
        std::env::var("INFER_BENCH_WORKLOAD").ok(),
        std::env::var("INFER_LORA_ADAPTERS").ok(),
    )
}
