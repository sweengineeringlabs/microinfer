use microinfer_throttle_api::{BuilderError, Throttle, ThrottleBuilder, ThrottleSvc};
use microinfer_throttle_spi::{SpiThrottle, SpiThrottleSvc};

/// Entry point for constructing a [`Throttle`] or [`ThrottleSvc`].
pub struct ThrottleHandler;

impl ThrottleHandler {
    /// Create a [`Throttle`] with the given concurrency capacity.
    pub fn with_capacity(capacity: usize) -> impl Throttle {
        SpiThrottle::from(capacity)
    }

    /// Assemble a [`ThrottleSvc`] from a [`Throttle`].
    pub fn build_service<T: Throttle>(throttle: T) -> Result<impl ThrottleSvc, BuilderError> {
        SpiThrottleSvc::builder(throttle).build()
    }
}
