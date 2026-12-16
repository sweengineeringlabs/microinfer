//! # inference-thread-config
//!
//! Thread-pool sizing and parallelism threshold configuration for inference workloads.

mod traits;
mod vo;

pub use traits::ThreadConfig;
pub use vo::AutoThreadConfig;

/// ```compile_fail
/// use inference_thread_config::traits::ThreadConfig;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}

/// ```compile_fail
/// use inference_thread_config::vo::AutoThreadConfig;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}
