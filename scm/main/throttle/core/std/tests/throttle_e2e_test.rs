use microinfer_throttle_api::{Throttle, ThrottleBuilder, ThrottleSvc};
use microinfer_throttle_std::{StdThrottle, StdThrottleSvc};

#[test]
fn test_try_acquire_e2e_happy() {
    let t = StdThrottle::from(2);
    let _p1 = t.try_acquire().unwrap();
    assert_eq!(t.available(), 1);
}
#[test]
fn test_try_acquire_e2e_error() {
    let t = StdThrottle::from(1);
    let _p1 = t.try_acquire().unwrap();
    assert!(t.try_acquire().is_none());
}
#[test]
fn test_try_acquire_e2e_edge() {
    let t = StdThrottle::from(0);
    assert_eq!(t.capacity(), 1);
    assert!(t.try_acquire().is_some());
}
#[test]
fn test_capacity_e2e_happy() {
    assert_eq!(StdThrottle::from(4).capacity(), 4);
}
#[test]
fn test_capacity_e2e_error() {
    assert_eq!(StdThrottle::from(0).capacity(), 1);
}
#[test]
fn test_capacity_e2e_edge() {
    assert_eq!(StdThrottle::from(1).capacity(), 1);
}
#[test]
fn test_available_e2e_happy() {
    assert_eq!(StdThrottle::from(3).available(), 3);
}
#[test]
fn test_available_e2e_error() {
    let t = StdThrottle::from(1);
    let _p = t.try_acquire().unwrap();
    assert_eq!(t.available(), 0);
}
#[test]
fn test_available_e2e_edge() {
    let t = StdThrottle::from(1);
    let p = t.try_acquire().unwrap();
    drop(p);
    assert_eq!(t.available(), 1);
}
#[test]
fn test_with_throttle_e2e_happy() {
    let _b = StdThrottleSvc::builder(StdThrottle::from(1)).with_throttle(StdThrottle::from(2));
}
#[test]
fn test_with_throttle_e2e_error() {
    let _b = StdThrottleSvc::builder(StdThrottle::from(0)).with_throttle(StdThrottle::from(1));
}
#[test]
fn test_with_throttle_e2e_edge() {
    let _b = StdThrottleSvc::builder(StdThrottle::from(1)).with_throttle(StdThrottle::from(1));
}
#[test]
fn test_build_e2e_happy() {
    assert!(StdThrottleSvc::builder(StdThrottle::from(2)).build().is_ok());
}
#[test]
fn test_build_e2e_error() {
    assert!(StdThrottleSvc::builder(StdThrottle::from(0)).build().is_ok());
}
#[test]
fn test_build_e2e_edge() {
    assert!(StdThrottleSvc::builder(StdThrottle::from(1)).build().is_ok());
}
#[test]
fn test_builder_e2e_happy() {
    let _ = StdThrottleSvc::builder(StdThrottle::from(2));
}
#[test]
fn test_builder_e2e_error() {
    let _ = StdThrottleSvc::builder(StdThrottle::from(0));
}
#[test]
fn test_builder_e2e_edge() {
    let _ = StdThrottleSvc::builder(StdThrottle::from(1));
}
