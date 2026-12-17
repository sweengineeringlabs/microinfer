//! # microinfer-bin
//!
//! Developer CLI entry point (`mictl`).

fn main() -> anyhow::Result<()> {
    microinfer_serve_handler::RuntimeHandler::run_mictl()
}
