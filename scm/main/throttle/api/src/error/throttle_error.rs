use thiserror::Error;

/// Error returned by [`crate::Throttle`] operations.
#[derive(Debug, Error)]
pub enum ThrottleError {
    /// Throttle capacity is exhausted.
    #[error("throttle at capacity ({0})")]
    AtCapacity(usize),
}
