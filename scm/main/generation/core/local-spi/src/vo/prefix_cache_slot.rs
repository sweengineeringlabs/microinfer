use std::sync::Arc;

use llmtensor_tensor_api::tensor_ops::TensorOps;
use microinfer_generation_lib::PrefixCacheEntry;
use microinfer_prefix_cache_api::PrefixCache;

/// Opaque handle to a [`PrefixCache`] instance storing [`PrefixCacheEntry`] values.
pub struct PrefixCacheSlot<T: TensorOps>(pub(crate) Arc<dyn PrefixCache<PrefixCacheEntry<T>>>);

impl<T: TensorOps> Clone for PrefixCacheSlot<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T: TensorOps> PrefixCacheSlot<T> {
    /// Wrap a [`PrefixCache`] implementation into a [`PrefixCacheSlot`].
    pub fn from_cache<C: PrefixCache<PrefixCacheEntry<T>> + 'static>(cache: C) -> Self {
        Self(Arc::new(cache))
    }
}
