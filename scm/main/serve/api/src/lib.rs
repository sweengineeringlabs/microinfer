//! # llmserve-api
//!
//! Pure domain contract for `llmserve`: defines [`LlmServeSvc`], [`LlmServeBuilder`],
//! [`BackendSpec`], [`ThreadConfig`], [`Throttle`], and [`ServeError`].

mod builder;
mod error;
pub mod model;
pub mod server;
pub mod thread_config;
pub mod throttle;
mod traits;

pub use builder::{BuilderError, LlmServeBuilder};
pub use error::{ServeError, ServeResult};
pub use traits::{BackendSpec, LlmServeSvc};

/// ```compile_fail
/// use microinfer_serve_api::builder::LlmServeBuilder;
/// ```
#[doc(hidden)]
pub fn _prove_builder_is_private() {}

/// ```compile_fail
/// use microinfer_serve_api::error::ServeError;
/// ```
#[doc(hidden)]
pub fn _prove_error_is_private() {}

/// ```compile_fail
/// use microinfer_serve_api::traits::LlmServeSvc;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}
