//! # microinfer-bin
//!
//! Inference HTTP daemon entry point (`inf`).

fn main() -> anyhow::Result<()> {
    microinfer_runtime_handler::RuntimeHandler::run_inf()
}
