use microinfer_throttle_api::{ThrottleBuilder, ThrottleSvc};
use microinfer_throttle_std::{StdThrottle, StdThrottleSvc};

#[test]
fn test_with_throttle() {
    let b = StdThrottleSvc::builder(StdThrottle::from(1)).with_throttle(StdThrottle::from(2));
    assert!(b.build().is_ok());
}

#[test]
fn test_build() {
    assert!(StdThrottleSvc::builder(StdThrottle::from(2)).build().is_ok());
}
