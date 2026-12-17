//! ```compile_fail
//! use microinfer_serve_spi::backend::vo::ModelSpec;
//! ```
//! # inference-backend
//!
//! Model-selection config VOs (`ModelSpec`, `ModelSource`, `ModelBackend`)
//! and [`LoadedBackendModel`] for `llmserve`.

mod vo;

pub use vo::{ModelBackend, ModelSource, ModelSpec, NativeRustBackendLoader};
