//! # microinfer-throttle-api
//!
//! Pure domain contract for admission control: defines [`Throttle`], [`ThrottleSvc`],
//! [`ThrottleBuilder`], and [`ThrottleError`].

mod builder;
mod error;
mod traits;

pub use builder::{BuilderError, ThrottleBuilder};
pub use error::ThrottleError;
pub use traits::{Throttle, ThrottleSvc};

/// ```compile_fail
/// use microinfer_throttle_api::builder::ThrottleBuilder;
/// ```
#[doc(hidden)]
pub fn _prove_builder_is_private() {}

/// ```compile_fail
/// use microinfer_throttle_api::error::ThrottleError;
/// ```
#[doc(hidden)]
pub fn _prove_error_is_private() {}

/// ```compile_fail
/// use microinfer_throttle_api::traits::Throttle;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}
