//! Inference HTTP daemon entry point (`inf`).

mod inf_cli;

#[global_allocator]
static GLOBAL_ALLOC: microinfer_runtime_spi::CountingAlloc = microinfer_runtime_spi::CountingAlloc;

fn main() -> anyhow::Result<()> {
    inf_cli::InfCli::run()
}
