//! llama.cpp-backed model backend.
//!
//! Everything in this crate is gated behind the `llama-cpp` feature. When
//! the feature is off, the crate compiles to an empty shell — workspace
//! builds don't require a C++ toolchain. When on, it exposes
//! `LlamaCppBackendLoader`, an `inference_backend_api::ModelBackendLoader` impl
//! that loads GGUF models via the `llama-cpp-2` crate.

#[cfg(feature = "llama-cpp")]
mod std;
#[cfg(feature = "llama-cpp")]
mod vo;

#[cfg(feature = "llama-cpp")]
pub use vo::LlamaCppBackendLoader;

/// ```compile_fail
/// use llmserver_llamacpp::std::std_model;
/// ```
#[doc(hidden)]
pub fn _prove_std_is_private() {}

/// ```compile_fail
/// use llmserver_llamacpp::vo::LlamaCppModel;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}
