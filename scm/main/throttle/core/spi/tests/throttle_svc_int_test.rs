use microinfer_throttle_api::{ThrottleBuilder, ThrottleSvc};
use microinfer_throttle_spi::{SpiThrottle, SpiThrottleSvc};

#[test]
fn test_builder_int() {
    assert!(SpiThrottleSvc::builder(SpiThrottle::from(2)).build().is_ok());
}
