//! # microinfer-runtime-spi
//!
//! Inference HTTP daemon — OpenAI-compatible chat + embedding endpoints.

mod error;
mod spi;
mod vo;

pub use error::{DaemonError, DaemonResult};
pub use spi::{SpiInferenceServer, SpiLlmServeSvc, SpiPolicyResolver, SpiWorkloadExecutor};
pub use vo::*;

/// ```compile_fail
/// use microinfer_runtime_spi::error::DaemonError;
/// ```
#[doc(hidden)]
pub fn _prove_error_is_private() {}

/// ```compile_fail
/// use microinfer_runtime_spi::vo::AppState;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}

/// ```compile_fail
/// use microinfer_runtime_spi::spi::SpiWorkloadExecutor;
/// ```
/// ```compile_fail
/// use microinfer_runtime_spi::spi::svc::SpiLlmServeSvc;
/// ```
/// ```compile_fail
/// use microinfer_runtime_spi::spi::builder::SpiLlmServeBuilder;
/// ```
#[doc(hidden)]
pub fn _prove_std_is_private() {}
