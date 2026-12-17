//! # inference-prefill
//!
//! Prompt prefill strategies for transforming full input sequences into initial KV-cache state and logits.

mod traits;
mod vo;

pub use traits::Prefill;
pub use vo::BatchPrefill;

/// ```compile_fail
/// use inference_prefill::traits::Prefill;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}

/// ```compile_fail
/// use inference_prefill::vo::BatchPrefill;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}
