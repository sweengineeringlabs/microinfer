use std::sync::RwLock;

use crate::backend::LoadedBackendModel;

/// Opaque session handle. Returned by `llminference_init`, consumed by the
/// other functions, freed by `llminference_destroy`.
pub struct LlmHandle {
    inner: RwLock<Option<LoadedBackendModel>>,
}

impl LlmHandle {
    /// Wrap a loaded model in a new session handle.
    pub fn new(model: LoadedBackendModel) -> Self {
        Self {
            inner: RwLock::new(Some(model)),
        }
    }

    /// Borrow the inner `RwLock` for read/write access at the FFI boundary.
    pub(crate) fn inner(&self) -> &RwLock<Option<LoadedBackendModel>> {
        &self.inner
    }
}
