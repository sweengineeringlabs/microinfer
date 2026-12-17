//! C-ABI bindings for llminference — `libllminference.{so,dll,dylib}`.

#![allow(clippy::missing_safety_doc)]

mod vo;

pub use vo::*;

/// ```compile_fail
/// use inference_ffi::vo::LlmHandle;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}
