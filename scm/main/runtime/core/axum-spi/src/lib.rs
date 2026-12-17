//! # microinfer-serve-std
//!
//! Inference HTTP daemon — OpenAI-compatible chat + embedding endpoints.

mod backend;
mod cli;
mod error;
mod ffi;
mod spi;
mod vo;

pub use backend::{ModelBackend, ModelSource, ModelSpec};
pub use cli::*;
pub use error::{DaemonError, DaemonResult};
pub use ffi::*;
pub use spi::{SpiInferenceServer, SpiLlmServeSvc};
pub use vo::*;

/// ```compile_fail
/// use microinfer_runtime_spi::error::DaemonError;
/// ```
#[doc(hidden)]
pub fn _prove_error_is_private() {}

/// ```compile_fail
/// use microinfer_runtime_spi::traits::Throttle;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}

/// ```compile_fail
/// use microinfer_runtime_spi::vo::AppState;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}

/// ```compile_fail
/// use microinfer_runtime_spi::spi::SharedWorkloadEngine;
/// ```
/// ```compile_fail
/// use microinfer_runtime_spi::spi::svc::SpiLlmServeSvc;
/// ```
/// ```compile_fail
/// use microinfer_runtime_spi::spi::builder::SpiLlmServeBuilder;
/// ```
#[doc(hidden)]
pub fn _prove_std_is_private() {}

/// ```compile_fail
/// use microinfer_runtime_spi::backend::ModelSpec;
/// ```
#[doc(hidden)]
pub fn _prove_backend_is_private() {}

/// ```compile_fail
/// use microinfer_runtime_spi::cli::Cli;
/// ```
#[doc(hidden)]
pub fn _prove_cli_is_private() {}

/// ```compile_fail
/// use microinfer_runtime_spi::ffi::LlmHandle;
/// ```
#[doc(hidden)]
pub fn _prove_ffi_is_private() {}


