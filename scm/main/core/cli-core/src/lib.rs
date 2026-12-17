//! # inference-cli-core
//!
//! Command definitions and execution logic for the `llmc` developer CLI.

mod vo;

pub use vo::Cli;

/// ```compile_fail
/// use inference_cli_core::vo::Cli;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}
