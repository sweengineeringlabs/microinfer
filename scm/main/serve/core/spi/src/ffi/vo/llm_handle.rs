use std::sync::RwLock;

use crate::Model;

/// Opaque session handle. Returned by `llminference_init`, consumed by the
/// other functions, freed by `llminference_destroy`.
///
/// The actual layout is private and may change between versions. The
/// handle pointer remains valid for the lifetime of the process after
/// init — destroy releases the inner model but not the outer struct, so
/// any stray pointer use returns `Destroyed` rather than segfaulting.
pub struct LlmHandle {
    // RwLock: many concurrent read-locks (one per in-flight call), one
    // exclusive write-lock (destroy). Option: None means destroyed.
    inner: RwLock<Option<Box<dyn Model>>>,
}

impl LlmHandle {
    /// Wrap a loaded model in a new session handle.
    pub fn new(model: Box<dyn Model>) -> Self {
        Self {
            inner: RwLock::new(Some(model)),
        }
    }

    /// Borrow the inner `RwLock` for read/write access at the FFI boundary.
    pub(crate) fn inner(&self) -> &RwLock<Option<Box<dyn Model>>> {
        &self.inner
    }
}
