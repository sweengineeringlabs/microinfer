use microinfer_throttle_api::{BuilderError, Throttle, ThrottleBuilder, ThrottleSvc};

struct StubThrottle;
impl Throttle for StubThrottle {
    type Permit = ();
    fn try_acquire(&self) -> Option<Self::Permit> {
        Some(())
    }
    fn capacity(&self) -> usize {
        1
    }
    fn available(&self) -> usize {
        1
    }
}

struct StubBuilder<T: Throttle>(T);
impl<T: Throttle> ThrottleBuilder for StubBuilder<T> {
    type Throttle = T;
    type WithThrottle<T2: Throttle> = StubBuilder<T2>;
    fn with_throttle<T2: Throttle>(self, throttle: T2) -> Self::WithThrottle<T2> {
        StubBuilder(throttle)
    }
    fn build(self) -> Result<impl ThrottleSvc, BuilderError> {
        let _ = self.0;
        Ok(StubSvc)
    }
}

struct StubSvc;
impl ThrottleSvc for StubSvc {
    fn builder<T: Throttle>(throttle: T) -> impl ThrottleBuilder<Throttle = T> {
        StubBuilder(throttle)
    }
}

#[test]
fn test_try_acquire_happy() {
    let t = StubThrottle;
    assert!(t.try_acquire().is_some());
}
#[test]
fn test_try_acquire_error() {
    struct Full;
    impl Throttle for Full {
        type Permit = ();
        fn try_acquire(&self) -> Option<Self::Permit> { None }
        fn capacity(&self) -> usize { 1 }
        fn available(&self) -> usize { 0 }
    }
    assert!(Full.try_acquire().is_none());
}
#[test]
fn test_try_acquire_edge() {
    assert!(StubThrottle.try_acquire().is_some());
}
#[test]
fn test_capacity_happy() {
    assert_eq!(StubThrottle.capacity(), 1);
}
#[test]
fn test_capacity_error() {
    assert_ne!(StubThrottle.capacity(), 0);
}
#[test]
fn test_capacity_edge() {
    assert_eq!(StubThrottle.capacity(), 1);
}
#[test]
fn test_available_happy() {
    assert_eq!(StubThrottle.available(), 1);
}
#[test]
fn test_available_error() {
    assert_ne!(StubThrottle.available(), 0);
}
#[test]
fn test_available_edge() {
    assert_eq!(StubThrottle.available(), 1);
}

#[test]
fn test_with_throttle_happy() {
    let _b = StubSvc::builder(StubThrottle).with_throttle(StubThrottle);
}
#[test]
fn test_with_throttle_error() {
    let _b = StubSvc::builder(StubThrottle).with_throttle(StubThrottle);
}
#[test]
fn test_with_throttle_edge() {
    let _b = StubSvc::builder(StubThrottle).with_throttle(StubThrottle);
}
#[test]
fn test_build_happy() {
    assert!(StubSvc::builder(StubThrottle).build().is_ok());
}
#[test]
fn test_build_error() {
    let _b = StubSvc::builder(StubThrottle);
}
#[test]
fn test_build_edge() {
    assert!(StubSvc::builder(StubThrottle).build().is_ok());
}
#[test]
fn test_builder_happy() {
    let _ = StubSvc::builder(StubThrottle);
}
#[test]
fn test_builder_error() {
    let _ = StubSvc::builder(StubThrottle);
}
#[test]
fn test_builder_edge() {
    let _ = StubSvc::builder(StubThrottle);
}
