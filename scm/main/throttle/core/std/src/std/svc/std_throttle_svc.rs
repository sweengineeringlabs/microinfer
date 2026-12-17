use microinfer_throttle_api::{Throttle, ThrottleBuilder, ThrottleSvc};

use super::super::builder::StdThrottleBuilder;

/// Standard [`ThrottleSvc`] implementation.
pub struct StdThrottleSvc;

impl ThrottleSvc for StdThrottleSvc {
    fn builder<T: Throttle>(throttle: T) -> impl ThrottleBuilder<Throttle = T> {
        StdThrottleBuilder::from(throttle)
    }
}
