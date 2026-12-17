//! ```compile_fail
//! use microinfer_serve_spi::llamacpp::vo::LlamaCppModel;
//! ```
//! llama.cpp-backed model backend.
//!
//! Everything in this crate is gated behind the `llama-cpp` feature. When
//! the feature is off, the crate compiles to an empty shell — workspace
//! builds don't require a C++ toolchain. When on, it exposes
//! `LlamaCppBackendLoader`, an `microinfer_serve_spi::ModelBackendLoader` impl
//! that loads GGUF models via the `llama-cpp-2` crate.

#[cfg(feature = "llama-cpp")]
mod spi;
#[cfg(feature = "llama-cpp")]
mod vo;

#[cfg(feature = "llama-cpp")]
pub use vo::LlamaCppBackendLoader;