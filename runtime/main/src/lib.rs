//! # inference-runtime
//!
//! Inference HTTP daemon — OpenAI-compatible chat + embedding endpoints.

mod error;
mod traits;
mod vo;

pub use error::{DaemonError, DaemonResult};
pub use traits::Throttle;
pub use vo::*;

/// ```compile_fail
/// use inference_runtime::error::DaemonError;
/// ```
#[doc(hidden)]
pub fn _prove_error_is_private() {}

/// ```compile_fail
/// use inference_runtime::traits::Throttle;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}

/// ```compile_fail
/// use inference_runtime::vo::AppState;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}
