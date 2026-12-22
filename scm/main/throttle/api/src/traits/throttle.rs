//! Admission control interface.
//!
//! A `Throttle` limits how many requests can hold compute resources at once.

/// Admission control for concurrent request handling.
pub trait Throttle: Send + Sync {
    /// Try to acquire a concurrency slot without waiting. Returns `false` if at capacity.
    fn try_acquire(&self) -> bool;

    /// Release a previously acquired concurrency slot.
    fn release(&self);

    /// Maximum concurrent slots this throttle allows.
    fn capacity(&self) -> usize;

    /// Slots currently available (capacity minus in-flight).
    fn available(&self) -> usize;
}
