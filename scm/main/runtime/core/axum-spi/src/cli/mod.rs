//! ```compile_fail
//! use microinfer_runtime_spi::cli::vo::Cli;
//! ```
//! # inference-cli-core
//!
//! Command definitions and execution logic for the `llmc` developer CLI.

mod vo;

pub use vo::{Cli, InferCli};


