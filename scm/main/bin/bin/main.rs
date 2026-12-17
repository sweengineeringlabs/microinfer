//! # microinfer-bin
//!
//! Inference HTTP daemon entry point (`inf`).

mod run;

fn main() -> anyhow::Result<()> {
    run::run_inf()
}
