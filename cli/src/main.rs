//! # inference-cli
//!
//! Binary entry point for the `llmc` developer CLI.

fn main() -> anyhow::Result<()> {
    inference_runtime_handler::RuntimeHandler::run_cli::<inference_cli_core::Cli>()
}
