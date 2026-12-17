use microinfer_throttle_api::{BuilderError, Throttle, ThrottleBuilder, ThrottleSvc};
use microinfer_throttle_std::{StdThrottle, StdThrottleSvc};

/// Entry point for constructing a [`Throttle`] or [`ThrottleSvc`].
pub struct ThrottleHandler;

impl ThrottleHandler {
    /// Create a [`Throttle`] with the given concurrency capacity.
    pub fn with_capacity(capacity: usize) -> impl Throttle {
        StdThrottle::from(capacity)
    }

    /// Assemble a [`ThrottleSvc`] from a [`Throttle`].
    pub fn build_service<T: Throttle>(throttle: T) -> Result<impl ThrottleSvc, BuilderError> {
        StdThrottleSvc::builder(throttle).build()
    }
}
