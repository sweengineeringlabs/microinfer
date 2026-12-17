use microinfer_serve_api::throttle::Throttle;

struct MockThrottle(usize);
impl Throttle for MockThrottle {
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

#[test]
fn test_try_acquire_happy() {
    assert!(MockThrottle(1).try_acquire().is_some());
}
#[test]
fn test_try_acquire_error() {
    assert!(MockThrottle(0).try_acquire().is_none());
}
#[test]
fn test_try_acquire_edge() {
    assert!(MockThrottle(usize::MAX).try_acquire().is_some());
}

#[test]
fn test_capacity_happy() {
    assert_eq!(MockThrottle(4).capacity(), 4);
}
#[test]
fn test_capacity_error() {
    assert_eq!(MockThrottle(0).capacity(), 0);
}
#[test]
fn test_capacity_edge() {
    assert_eq!(MockThrottle(1).capacity(), 1);
}

#[test]
fn test_available_happy() {
    assert_eq!(MockThrottle(4).available(), 4);
}
#[test]
fn test_available_error() {
    assert_eq!(MockThrottle(0).available(), 0);
}
#[test]
fn test_available_edge() {
    assert_eq!(MockThrottle(1).available(), 1);
}
