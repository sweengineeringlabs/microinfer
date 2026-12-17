//! # microinfer-bin
//!
//! Inference HTTP daemon entry point (`inf`).

fn main() -> anyhow::Result<()> {
    microinfer_serve_handler::RuntimeHandler::run_inf()
}
