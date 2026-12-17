//! ```compile_fail
//! use microinfer_serve_spi::backend::vo::ModelSpec;
//! ```
//! # inference-backend
//!
//! Shared backend traits (`Model`, `ModelBackendLoader`) and model-selection
//! config VOs (`ModelSpec`, `ModelSource`, `ModelBackend`) for `llmserve`.

mod traits;
mod vo;

pub use traits::{Model, ModelBackendLoader};
pub use vo::{ModelBackend, ModelSource, ModelSpec};