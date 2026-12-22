use microinfer_throttle_api::{Throttle, ThrottleBuilder, ThrottleSvc};

/// Stateless dispatch handler for [`ThrottleSvc`].
pub struct ThrottleHandler;

impl ThrottleHandler {
    /// Try to acquire a slot from a [`Throttle`] implementation.
    #[tracing::instrument(skip_all, fields(domain = "throttle", op = "try_acquire"))]
    pub fn try_acquire<T: Throttle>(throttle: &T) -> bool {
        let acquired = throttle.try_acquire();
        tracing::debug!(
            domain = "throttle",
            op = "try_acquire",
            acquired,
            available = throttle.available()
        );
        acquired
    }

    /// Release a slot back to a [`Throttle`] implementation.
    #[tracing::instrument(skip_all, fields(domain = "throttle", op = "release"))]
    pub fn release<T: Throttle>(throttle: &T) {
        throttle.release();
        tracing::debug!(
            domain = "throttle",
            op = "release",
            available = throttle.available()
        );
    }

    /// Query capacity and available permits through a [`ThrottleSvc`] implementation.
    #[tracing::instrument(skip_all, fields(domain = "throttle", op = "capacity"))]
    pub fn capacity<S: ThrottleSvc, T: Throttle + 'static>(throttle: T) -> (usize, usize) {
        let built = <S as ThrottleSvc>::builder(throttle).build();
        let cap = built.capacity();
        let avail = built.available();
        tracing::debug!(domain = "throttle", op = "capacity", capacity = cap, available = avail);
        (cap, avail)
    }
}
