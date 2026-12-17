use microinfer_throttle_api::{Throttle, ThrottleBuilder, ThrottleSvc};
use microinfer_throttle_std::{StdThrottle, StdThrottleSvc};

#[test]
fn test_try_acquire_int_happy() {
    let t = StdThrottle::from(2);
    assert!(t.try_acquire().is_some());
}
#[test]
fn test_try_acquire_int_error() {
    let t = StdThrottle::from(1);
    let _p = t.try_acquire().unwrap();
    assert!(t.try_acquire().is_none());
}
#[test]
fn test_try_acquire_int_edge() {
    let t = StdThrottle::from(0);
    assert!(t.try_acquire().is_some());
}
#[test]
fn test_capacity_int_happy() {
    assert_eq!(StdThrottle::from(8).capacity(), 8);
}
#[test]
fn test_capacity_int_error() {
    assert_eq!(StdThrottle::from(0).capacity(), 1);
}
#[test]
fn test_capacity_int_edge() {
    assert_eq!(StdThrottle::from(1).capacity(), 1);
}
#[test]
fn test_available_int_happy() {
    assert_eq!(StdThrottle::from(5).available(), 5);
}
#[test]
fn test_available_int_error() {
    let t = StdThrottle::from(1);
    let _p = t.try_acquire().unwrap();
    assert_eq!(t.available(), 0);
}
#[test]
fn test_available_int_edge() {
    let t = StdThrottle::from(2);
    let p = t.try_acquire().unwrap();
    drop(p);
    assert_eq!(t.available(), 2);
}
#[test]
fn test_with_throttle_int_happy() {
    let _b = StdThrottleSvc::builder(StdThrottle::from(1)).with_throttle(StdThrottle::from(2));
}
#[test]
fn test_with_throttle_int_error() {
    let _b = StdThrottleSvc::builder(StdThrottle::from(0)).with_throttle(StdThrottle::from(1));
}
#[test]
fn test_with_throttle_int_edge() {
    let _b = StdThrottleSvc::builder(StdThrottle::from(1)).with_throttle(StdThrottle::from(1));
}
#[test]
fn test_build_int_happy() {
    assert!(StdThrottleSvc::builder(StdThrottle::from(2)).build().is_ok());
}
#[test]
fn test_build_int_error() {
    assert!(StdThrottleSvc::builder(StdThrottle::from(0)).build().is_ok());
}
#[test]
fn test_build_int_edge() {
    assert!(StdThrottleSvc::builder(StdThrottle::from(1)).build().is_ok());
}
#[test]
fn test_builder_int_happy() {
    let _ = StdThrottleSvc::builder(StdThrottle::from(2));
}
#[test]
fn test_builder_int_error() {
    let _ = StdThrottleSvc::builder(StdThrottle::from(0));
}
#[test]
fn test_builder_int_edge() {
    let _ = StdThrottleSvc::builder(StdThrottle::from(1));
}
