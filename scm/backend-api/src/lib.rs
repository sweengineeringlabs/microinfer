//! # inference-backend
//!
//! Shared backend traits (`Model`, `ModelBackendLoader`) and model-selection
//! config VOs (`ModelSpec`, `ModelSource`, `ModelBackend`) for `llmserve`.

mod traits;
mod vo;

pub use traits::{Model, ModelBackendLoader};
pub use vo::{ModelBackend, ModelSource, ModelSpec};

/// ```compile_fail
/// use inference_backend::vo::ModelSpec;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}

/// ```compile_fail
/// use inference_backend::traits::Model;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}
