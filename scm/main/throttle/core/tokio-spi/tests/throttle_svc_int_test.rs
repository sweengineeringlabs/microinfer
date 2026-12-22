use microinfer_throttle_api::{ThrottleBuilder, ThrottleSvc};
use microinfer_throttle_spi::{SpiThrottle, SpiThrottleSvc};

#[test]
fn test_builder_int() {
    { let svc = SpiThrottleSvc::builder(SpiThrottle::from(2)).build(); assert!(std::mem::size_of_val(&svc) > 0); }
}
