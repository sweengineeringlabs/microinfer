//! # microinfer-model-spi
//!
//! Core SPI implementation for `model` (`SpiInferenceModel`, `SpiModelSvc`).
//!
//! ```compile_fail,E0603
//! use microinfer_model_spi::spi::SpiInferenceModel;
//! ```
//! ```compile_fail,E0603
//! use microinfer_model_spi::spi::svc::SpiModelSvc;
//! ```
//! ```compile_fail,E0603
//! use microinfer_model_spi::vo::ModelSourceSpec;
//! ```

mod spi;
mod vo;

pub use spi::{SpiInferenceModel, SpiModelSvc};
pub use vo::{ModelSourceKind, ModelSourceSpec, NativeRustModelLoader};
