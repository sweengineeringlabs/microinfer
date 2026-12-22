use microinfer_throttle_api::{Throttle, ThrottleBuilder};

/// Standard [`ThrottleBuilder`] implementation.
pub(crate) struct SpiThrottleBuilder<T: Throttle>(T);

impl<T: Throttle> From<T> for SpiThrottleBuilder<T> {
    fn from(throttle: T) -> Self {
        Self(throttle)
    }
}

impl<T: Throttle> ThrottleBuilder for SpiThrottleBuilder<T> {
    fn build(self) -> impl Throttle {
        self.0
    }
}
