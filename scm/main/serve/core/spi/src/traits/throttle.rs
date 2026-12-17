//! Admission control interface.
//!
//! A `Throttle` limits how many requests can hold compute resources at once.
//! Implementations decide the backing mechanism (semaphore, token bucket, etc.).

/// Admission control for concurrent request handling.
pub trait Throttle: Send + Sync {
    /// RAII permit held for the duration of one request's compute work.
    /// The throttle slot is released when the permit is dropped.
    type Permit: Send + Sync;

    /// Try to acquire a permit without waiting. Returns `None` if at capacity.
    fn try_acquire(&self) -> Option<Self::Permit>;

    /// Maximum concurrent permits this throttle allows.
    fn capacity(&self) -> usize;

    /// Permits currently available (capacity minus in-flight).
    fn available(&self) -> usize;
}
