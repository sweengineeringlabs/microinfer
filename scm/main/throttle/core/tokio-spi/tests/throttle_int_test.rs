use microinfer_throttle_api::{Throttle, ThrottleBuilder, ThrottleSvc};
use microinfer_throttle_spi::{SpiThrottle, SpiThrottleSvc};

#[test]
fn test_try_acquire_int_happy() {
    let t = SpiThrottle::from(2);
    assert!(t.try_acquire());
}

#[test]
fn test_try_acquire_int_error() {
    let t = SpiThrottle::from(1);
    assert!(t.try_acquire());
    assert!(!t.try_acquire());
}

#[test]
fn test_release_int_happy() {
    let t = SpiThrottle::from(1);
    assert!(t.try_acquire());
    t.release();
    assert_eq!(t.available(), 1);
}

#[test]
fn test_capacity_int_happy() {
    assert_eq!(SpiThrottle::from(4).capacity(), 4);
}

#[test]
fn test_available_int_happy() {
    let t = SpiThrottle::from(3);
    assert!(t.try_acquire());
    assert_eq!(t.available(), 2);
    t.release();
    assert_eq!(t.available(), 3);
}

#[test]
fn test_build_int_happy() {
    let built = SpiThrottleSvc::builder(SpiThrottle::from(2)).build();
    assert_eq!(built.capacity(), 2);
}
