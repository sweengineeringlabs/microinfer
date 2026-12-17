//! ```compile_fail
//! use microinfer_serve_spi::llamacpp::vo::LlamaCppBackendLoader;
//! ```
//! llama.cpp-backed model backend.

mod vo;

#[cfg(feature = "backend-llama-cpp")]
pub use vo::LlamaCppBackendLoader;
