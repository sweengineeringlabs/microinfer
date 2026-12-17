//! Semaphore-backed `Throttle` implementation.

use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use microinfer_throttle_api::Throttle;

/// Limits concurrency via a `tokio::sync::Semaphore`.
pub struct StdThrottle {
    semaphore: Arc<Semaphore>,
    capacity: usize,
}

impl From<usize> for StdThrottle {
    fn from(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            semaphore: Arc::new(Semaphore::new(capacity)),
            capacity,
        }
    }
}

impl Throttle for StdThrottle {
    type Permit = OwnedSemaphorePermit;

    fn try_acquire(&self) -> Option<Self::Permit> {
        Arc::clone(&self.semaphore).try_acquire_owned().ok()
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn available(&self) -> usize {
        self.semaphore.available_permits()
    }
}
