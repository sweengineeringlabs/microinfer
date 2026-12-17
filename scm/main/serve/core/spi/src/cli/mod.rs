//! ```compile_fail
//! use microinfer_serve_spi::cli::vo::Cli;
//! ```
//! # inference-cli-core
//!
//! Command definitions and execution logic for the `llmc` developer CLI.

mod infer_args;
mod infer_cli;
mod vo;

pub use infer_cli::InferCli;
pub use vo::Cli;
