//! Inference HTTP daemon entry point (`inf`).

mod inf_cli;

fn main() -> anyhow::Result<()> {
    inf_cli::InfCli::run()
}
