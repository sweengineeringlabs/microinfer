use microinfer_serve_api::throttle::Throttle;
use microinfer_serve_spi::SpiThrottle;

#[test]
fn test_try_acquire_admits_happy() {
    let t = SpiThrottle::from(2);
    let permit = t.try_acquire();
    assert!(permit.is_some());
    assert_eq!(t.available(), 1);
}

#[test]
fn test_try_acquire_at_capacity_error() {
    let t = SpiThrottle::from(1);
    let _p1 = t.try_acquire().unwrap();
    assert!(t.try_acquire().is_none());
}

#[test]
fn test_try_acquire_drop_restores_edge() {
    let t = SpiThrottle::from(1);
    {
        let _p1 = t.try_acquire().unwrap();
        assert_eq!(t.available(), 0);
    }
    assert!(t.try_acquire().is_some());
}

#[test]
fn test_capacity_positive_happy() {
    let t = SpiThrottle::from(4);
    assert_eq!(t.capacity(), 4);
}

#[test]
fn test_capacity_zero_clamped_error() {
    let t = SpiThrottle::from(0);
    assert_eq!(t.capacity(), 1);
}

#[test]
fn test_capacity_large_edge() {
    let t = SpiThrottle::from(1024);
    assert_eq!(t.capacity(), 1024);
}

#[test]
fn test_available_initial_happy() {
    let t = SpiThrottle::from(3);
    assert_eq!(t.available(), 3);
}

#[test]
fn test_available_exhausted_error() {
    let t = SpiThrottle::from(1);
    let _p = t.try_acquire().unwrap();
    assert_eq!(t.available(), 0);
}

#[test]
fn test_available_after_partial_acquire_edge() {
    let t = SpiThrottle::from(3);
    let _p1 = t.try_acquire().unwrap();
    let _p2 = t.try_acquire().unwrap();
    assert_eq!(t.available(), 1);
}
