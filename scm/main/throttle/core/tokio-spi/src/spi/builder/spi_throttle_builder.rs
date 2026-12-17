use microinfer_throttle_api::{BuilderError, Throttle, ThrottleBuilder, ThrottleSvc};

use super::super::svc::SpiThrottleSvc;

/// Standard [`ThrottleBuilder`] implementation.
pub(crate) struct SpiThrottleBuilder<T: Throttle>(T);

impl<T: Throttle> From<T> for SpiThrottleBuilder<T> {
    fn from(throttle: T) -> Self {
        Self(throttle)
    }
}

impl<T: Throttle> ThrottleBuilder for SpiThrottleBuilder<T> {
    type Throttle = T;
    type WithThrottle<T2: Throttle> = SpiThrottleBuilder<T2>;

    fn with_throttle<T2: Throttle>(self, throttle: T2) -> Self::WithThrottle<T2> {
        SpiThrottleBuilder(throttle)
    }

    fn build(self) -> Result<impl ThrottleSvc, BuilderError> {
        let _ = self.0;
        Ok(SpiThrottleSvc)
    }
}
