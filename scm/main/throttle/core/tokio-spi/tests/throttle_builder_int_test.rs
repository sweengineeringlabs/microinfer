use microinfer_throttle_api::{ThrottleBuilder, ThrottleSvc};
use microinfer_throttle_spi::{SpiThrottle, SpiThrottleSvc};

#[test]
fn test_with_throttle_int() {
    let b = SpiThrottleSvc::builder(SpiThrottle::from(1)).with_throttle(SpiThrottle::from(2));
    assert!(b.build().is_ok());
}

#[test]
fn test_build_int() {
    assert!(SpiThrottleSvc::builder(SpiThrottle::from(2)).build().is_ok());
}
