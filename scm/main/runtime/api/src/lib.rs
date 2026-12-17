//! # microinfer-runtime-api
//!
//! Pure domain contract for `runtime`: defines [`LlmServeSvc`], [`LlmServeBuilder`],
//! [`backend::BackendSpec`], and [`ServeError`].

pub mod backend;
mod builder;
mod error;
pub mod server;
mod traits;

pub use builder::{BuilderError, LlmServeBuilder};
pub use error::{ServeError, ServeResult};
pub use traits::LlmServeSvc;

/// ```compile_fail
/// use microinfer_runtime_api::builder::LlmServeBuilder;
/// ```
#[doc(hidden)]
pub fn _prove_builder_is_private() {}

/// ```compile_fail
/// use microinfer_runtime_api::error::ServeError;
/// ```
#[doc(hidden)]
pub fn _prove_error_is_private() {}

/// ```compile_fail
/// use microinfer_runtime_api::traits::LlmServeSvc;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}
