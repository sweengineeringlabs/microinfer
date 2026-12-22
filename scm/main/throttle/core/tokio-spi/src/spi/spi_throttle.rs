//! Semaphore-backed `Throttle` implementation.

use std::sync::Arc;
use tokio::sync::Semaphore;

use microinfer_throttle_api::Throttle;

/// Limits concurrency via a `tokio::sync::Semaphore`.
pub struct SpiThrottle {
    semaphore: Arc<Semaphore>,
    capacity: usize,
}

impl From<usize> for SpiThrottle {
    fn from(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            semaphore: Arc::new(Semaphore::new(capacity)),
            capacity,
        }
    }
}

impl Throttle for SpiThrottle {
    fn try_acquire(&self) -> bool {
        match self.semaphore.try_acquire() {
            Ok(permit) => {
                permit.forget();
                true
            }
            Err(_) => false,
        }
    }

    fn release(&self) {
        if self.semaphore.available_permits() < self.capacity {
            self.semaphore.add_permits(1);
        }
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn available(&self) -> usize {
        self.semaphore.available_permits()
    }
}
