//! # microinfer-thread-config-api
//!
//! Pure domain contract for thread-pool configuration: defines [`ThreadConfig`],
//! [`ThreadConfigSvc`], [`ThreadConfigBuilder`], and [`ThreadConfigError`].

mod builder;
mod error;
mod traits;

pub use builder::{BuilderError, ThreadConfigBuilder};
pub use error::ThreadConfigError;
pub use traits::{ThreadConfig, ThreadConfigSvc};

/// ```compile_fail
/// use microinfer_thread_config_api::builder::ThreadConfigBuilder;
/// ```
#[doc(hidden)]
pub fn _prove_builder_is_private() {}

/// ```compile_fail
/// use microinfer_thread_config_api::error::ThreadConfigError;
/// ```
#[doc(hidden)]
pub fn _prove_error_is_private() {}

/// ```compile_fail
/// use microinfer_thread_config_api::traits::ThreadConfig;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}
