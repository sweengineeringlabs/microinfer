use microinfer_throttle_api::{ThrottleBuilder, ThrottleSvc};
use microinfer_throttle_std::{StdThrottle, StdThrottleSvc};

#[test]
fn test_builder() {
    assert!(StdThrottleSvc::builder(StdThrottle::from(2)).build().is_ok());
}
