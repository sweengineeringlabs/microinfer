//! # microinfer-serve-std
//!
//! Inference HTTP daemon — OpenAI-compatible chat + embedding endpoints.

mod backend;
mod cli;
mod error;
mod ffi;
mod generation;
mod prefill;
mod spi;
mod thread_config;
mod traits;
mod vo;

pub use backend::*;
pub use cli::*;
pub use error::{DaemonError, DaemonResult};
pub use ffi::*;
pub use generation::*;
pub use prefill::*;
pub use thread_config::*;
pub use traits::Throttle;
pub use vo::*;

#[cfg(test)]
#[ctor::ctor]
fn init_test_runtime() {
    generation::sampling_buffer::init_test_runtime();
}

/// ```compile_fail
/// use microinfer_serve_spi::error::DaemonError;
/// ```
#[doc(hidden)]
pub fn _prove_error_is_private() {}

/// ```compile_fail
/// use microinfer_serve_spi::traits::Throttle;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}

/// ```compile_fail
/// use microinfer_serve_spi::vo::AppState;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}

/// ```compile_fail
/// use microinfer_serve_spi::spi::SharedWorkloadEngine;
/// ```
#[doc(hidden)]
pub fn _prove_std_is_private() {}

/// ```compile_fail
/// use microinfer_serve_spi::backend::Model;
/// ```
#[doc(hidden)]
pub fn _prove_backend_is_private() {}

/// ```compile_fail
/// use microinfer_serve_spi::cli::Cli;
/// ```
#[doc(hidden)]
pub fn _prove_cli_is_private() {}

/// ```compile_fail
/// use microinfer_serve_spi::generation::Generator;
/// ```
#[doc(hidden)]
pub fn _prove_generation_is_private() {}

/// ```compile_fail
/// use microinfer_serve_spi::prefill::Prefill;
/// ```
#[doc(hidden)]
pub fn _prove_prefill_is_private() {}

/// ```compile_fail
/// use microinfer_serve_spi::thread_config::ThreadConfig;
/// ```
#[doc(hidden)]
pub fn _prove_thread_config_is_private() {}

/// ```compile_fail
/// use microinfer_serve_spi::ffi::LlmHandle;
/// ```
#[doc(hidden)]
pub fn _prove_ffi_is_private() {}
