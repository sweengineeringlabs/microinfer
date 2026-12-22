use microinfer_throttle_api::{Throttle, ThrottleBuilder, ThrottleSvc};
use microinfer_throttle_spi::{SpiThrottle, SpiThrottleSvc};

#[test]
fn test_build_int() {
    let built = SpiThrottleSvc::builder(SpiThrottle::from(2)).build();
    assert_eq!(built.capacity(), 2);
}
