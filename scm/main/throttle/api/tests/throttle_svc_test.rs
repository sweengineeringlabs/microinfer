use microinfer_throttle_api::{Throttle, ThrottleBuilder, ThrottleSvc};

struct StubThrottle(usize);
impl Throttle for StubThrottle {
    fn try_acquire(&self) -> bool {
        self.0 > 0
    }
    fn release(&self) {}
    fn capacity(&self) -> usize {
        self.0
    }
    fn available(&self) -> usize {
        self.0
    }
}

struct MockSvc;
impl ThrottleSvc for MockSvc {
    fn builder<T: Throttle + 'static>(throttle: T) -> impl ThrottleBuilder {
        MockBuilder(throttle)
    }
}

struct MockBuilder<T: Throttle>(T);
impl<T: Throttle> ThrottleBuilder for MockBuilder<T> {
    fn build(self) -> impl Throttle {
        self.0
    }
}

#[test]
fn test_builder_happy() {
    let built = MockSvc::builder(StubThrottle(4)).build();
    assert_eq!(built.capacity(), 4);
}

#[test]
fn test_builder_error() {
    let built = MockSvc::builder(StubThrottle(0)).build();
    assert!(!built.try_acquire());
}

#[test]
fn test_builder_edge() {
    let built = MockSvc::builder(StubThrottle(1)).build();
    assert_eq!(built.available(), 1);
}
