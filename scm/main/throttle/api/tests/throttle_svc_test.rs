use microinfer_throttle_api::{BuilderError, Throttle, ThrottleBuilder, ThrottleSvc};

struct StubThrottle(usize);
impl Throttle for StubThrottle {
    type Permit = ();
    fn try_acquire(&self) -> Option<Self::Permit> {
        if self.0 > 0 { Some(()) } else { None }
    }
    fn capacity(&self) -> usize {
        self.0
    }
    fn available(&self) -> usize {
        self.0
    }
}

struct MockSvc;
impl ThrottleSvc for MockSvc {
    fn builder<T: Throttle>(throttle: T) -> impl ThrottleBuilder<Throttle = T> {
        MockBuilder(throttle)
    }
}

struct MockBuilder<T: Throttle>(T);
impl<T: Throttle> ThrottleBuilder for MockBuilder<T> {
    type Throttle = T;
    type WithThrottle<T2: Throttle> = MockBuilder<T2>;
    fn with_throttle<T2: Throttle>(self, throttle: T2) -> Self::WithThrottle<T2> {
        MockBuilder(throttle)
    }
    fn build(self) -> Result<impl ThrottleSvc, BuilderError> {
        if self.0.capacity() == 0 {
            return Err(BuilderError::AtCapacity(0));
        }
        Ok(MockSvc)
    }
}

#[test]
fn test_builder_happy() {
    assert!(MockSvc::builder(StubThrottle(4)).build().is_ok());
}

#[test]
fn test_builder_error() {
    assert!(MockSvc::builder(StubThrottle(0)).build().is_err());
}

#[test]
fn test_builder_edge() {
    assert!(MockSvc::builder(StubThrottle(1)).build().is_ok());
}
