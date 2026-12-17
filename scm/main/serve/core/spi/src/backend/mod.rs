//! ```compile_fail
//! use microinfer_serve_spi::backend::vo::ModelSpec;
//! ```
//! # inference-backend
//!
//! Model-selection config VOs (`ModelSpec`, `ModelSource`, `ModelBackend`)
//! and [`LoadedBackendModel`] for `llmserve`.

mod default_model;
mod loaded_backend_model;
mod native_rust_backend_loader;
mod vo;

pub use loaded_backend_model::LoadedBackendModel;
pub use vo::{ModelBackend, ModelSource, ModelSpec};
