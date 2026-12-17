use microinfer_throttle_api::{BuilderError, Throttle, ThrottleBuilder, ThrottleSvc};

use super::super::svc::StdThrottleSvc;

/// Standard [`ThrottleBuilder`] implementation.
pub(crate) struct StdThrottleBuilder<T: Throttle>(T);

impl<T: Throttle> From<T> for StdThrottleBuilder<T> {
    fn from(throttle: T) -> Self {
        Self(throttle)
    }
}

impl<T: Throttle> ThrottleBuilder for StdThrottleBuilder<T> {
    type Throttle = T;
    type WithThrottle<T2: Throttle> = StdThrottleBuilder<T2>;

    fn with_throttle<T2: Throttle>(self, throttle: T2) -> Self::WithThrottle<T2> {
        StdThrottleBuilder(throttle)
    }

    fn build(self) -> Result<impl ThrottleSvc, BuilderError> {
        let _ = self.0;
        Ok(StdThrottleSvc)
    }
}
