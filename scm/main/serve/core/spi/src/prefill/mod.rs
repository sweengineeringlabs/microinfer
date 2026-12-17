//! ```compile_fail
//! use microinfer_serve_spi::prefill::vo::BatchPrefill;
//! ```
//! # inference-prefill
//!
//! Prompt prefill strategies for transforming full input sequences into initial KV-cache state and logits.

mod traits;
mod vo;

pub use traits::Prefill;
pub use vo::BatchPrefill;