//! ```compile_fail
//! use microinfer_runtime_spi::backend::vo::ModelSpec;
//! ```
//! # inference-backend
//!
//! Model-selection config VOs (`ModelSpec`, `ModelSource`, `ModelBackend`).

mod vo;

pub use vo::{ModelBackend, ModelSource, ModelSpec};

