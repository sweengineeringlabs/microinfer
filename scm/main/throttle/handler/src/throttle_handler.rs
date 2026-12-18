use microinfer_throttle_api::Throttle;
use microinfer_throttle_spi::SpiThrottle;

/// Entry point for constructing a [`Throttle`].
pub struct ThrottleHandler;

impl ThrottleHandler {
    /// Create a [`Throttle`] with the given concurrency capacity.
    pub fn with_capacity(capacity: usize) -> impl Throttle {
        SpiThrottle::from(capacity)
    }
}
