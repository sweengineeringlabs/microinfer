//! # microinfer-bin
//!
//! Developer CLI entry point (`mictl`).

fn main() -> anyhow::Result<()> {
    microinfer_runtime_handler::RuntimeHandler::run_mictl()
}
