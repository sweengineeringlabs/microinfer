use std::sync::atomic::{AtomicUsize, Ordering};

use microinfer_throttle_api::{Throttle, ThrottleBuilder, ThrottleSvc};

struct StubThrottle(AtomicUsize);
impl StubThrottle {
    fn new(n: usize) -> Self {
        Self(AtomicUsize::new(n))
    }
}
impl Throttle for StubThrottle {
    fn try_acquire(&self) -> bool {
        self.0
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1))
            .is_ok()
    }
    fn release(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
    fn capacity(&self) -> usize {
        1
    }
    fn available(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

struct StubBuilder<T: Throttle>(T);
impl<T: Throttle> ThrottleBuilder for StubBuilder<T> {
    fn build(self) -> impl Throttle {
        self.0
    }
}

struct StubSvc;
impl ThrottleSvc for StubSvc {
    fn builder<T: Throttle + 'static>(throttle: T) -> impl ThrottleBuilder {
        StubBuilder(throttle)
    }
}

#[test]
fn test_try_acquire_happy() {
    let t = StubThrottle::new(1);
    assert!(t.try_acquire());
}
#[test]
fn test_try_acquire_error() {
    let t = StubThrottle::new(0);
    assert!(!t.try_acquire());
}
#[test]
fn test_try_acquire_edge() {
    let t = StubThrottle::new(1);
    assert!(t.try_acquire());
    assert!(!t.try_acquire());
}
#[test]
fn test_release_happy() {
    let t = StubThrottle::new(1);
    assert!(t.try_acquire());
    t.release();
    assert_eq!(t.available(), 1);
}
#[test]
fn test_release_error() {
    let t = StubThrottle::new(0);
    t.release();
    assert!(t.available() >= 1);
}
#[test]
fn test_release_edge() {
    let t = StubThrottle::new(1);
    assert!(t.try_acquire());
    t.release();
    assert!(t.try_acquire());
}
#[test]
fn test_capacity_happy() {
    assert_eq!(StubThrottle::new(1).capacity(), 1);
}
#[test]
fn test_capacity_error() {
    assert_ne!(StubThrottle::new(1).capacity(), 0);
}
#[test]
fn test_capacity_edge() {
    assert!(StubThrottle::new(1).capacity() >= 1);
}
#[test]
fn test_available_happy() {
    assert_eq!(StubThrottle::new(1).available(), 1);
}
#[test]
fn test_available_error() {
    assert_eq!(StubThrottle::new(0).available(), 0);
}
#[test]
fn test_available_edge() {
    let t = StubThrottle::new(1);
    assert!(t.available() <= t.capacity());
}
#[test]
fn test_build_happy() {
    let built = StubSvc::builder(StubThrottle::new(1)).build();
    assert_eq!(built.capacity(), 1);
}
#[test]
fn test_build_edge() {
    let built = StubSvc::builder(StubThrottle::new(1)).build();
    assert_eq!(built.available(), 1);
}
#[test]
fn test_builder_happy() {
    let built = StubSvc::builder(StubThrottle::new(1)).build();
    assert!(built.try_acquire());
}
#[test]
fn test_builder_error() {
    let built = StubSvc::builder(StubThrottle::new(0)).build();
    assert!(!built.try_acquire());
}
#[test]
fn test_builder_edge() {
    let built = StubSvc::builder(StubThrottle::new(1)).build();
    assert_eq!(built.capacity(), 1);
}
