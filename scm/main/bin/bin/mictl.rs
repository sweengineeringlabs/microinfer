//! # microinfer-bin
//!
//! Developer CLI entry point (`mictl`).

mod run;

fn main() -> anyhow::Result<()> {
    run::run_mictl()
}
