//! ```compile_fail
//! use microinfer_serve_spi::llamacpp::llama_cpp_model::LlamaCppModel;
//! ```
//! llama.cpp-backed model backend.

#[cfg(feature = "backend-llama-cpp")]
mod llama_cpp_backend_loader;
#[cfg(feature = "backend-llama-cpp")]
mod llama_cpp_model;
#[cfg(feature = "backend-llama-cpp")]
mod spi;

#[cfg(feature = "backend-llama-cpp")]
pub use llama_cpp_backend_loader::LlamaCppBackendLoader;
#[cfg(feature = "backend-llama-cpp")]
pub use llama_cpp_model::LlamaCppModel;
#[cfg(feature = "backend-llama-cpp")]
pub(crate) use llama_cpp_model::LlamaCppTextCompleter;
