//! # inference-generation
//!
//! Text generation engine — sampling, streaming, prefix caching, and chat templates.

mod api;
pub(crate) mod core;
mod saf;

pub use saf::*;

#[cfg(test)]
#[ctor::ctor]
fn init_test_runtime() {
    core::init_test_runtime();
}

/// ```compile_fail
/// use inference_generation::api::GenerationConfig;
/// ```
#[doc(hidden)]
pub fn _prove_api_is_private() {}

/// ```compile_fail
/// use inference_generation::core::generator::Generator;
/// ```
#[doc(hidden)]
pub fn _prove_core_is_private() {}

/// ```compile_fail
/// use inference_generation::saf::Generator;
/// ```
#[doc(hidden)]
pub fn _prove_saf_is_private() {}
