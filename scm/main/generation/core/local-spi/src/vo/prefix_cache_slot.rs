use std::sync::Arc;

use microinfer_generation_lib::PrefixCacheEntry;
use microinfer_prefix_cache_api::PrefixCache;

/// Opaque handle to a [`PrefixCache`] instance storing [`PrefixCacheEntry`] values.
pub struct PrefixCacheSlot(pub(crate) Arc<dyn PrefixCache<PrefixCacheEntry>>);

impl Clone for PrefixCacheSlot {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl PrefixCacheSlot {
    /// Wrap a [`PrefixCache`] implementation into a [`PrefixCacheSlot`].
    pub fn from_cache<C: PrefixCache<PrefixCacheEntry> + 'static>(cache: C) -> Self {
        Self(Arc::new(cache))
    }
}
