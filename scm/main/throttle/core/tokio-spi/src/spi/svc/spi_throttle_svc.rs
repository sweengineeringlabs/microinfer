use microinfer_throttle_api::{Throttle, ThrottleBuilder, ThrottleSvc};

use super::super::builder::SpiThrottleBuilder;

/// Standard [`ThrottleSvc`] implementation.
pub struct SpiThrottleSvc;

impl ThrottleSvc for SpiThrottleSvc {
    fn builder<T: Throttle + 'static>(throttle: T) -> impl ThrottleBuilder {
        SpiThrottleBuilder::from(throttle)
    }
}
