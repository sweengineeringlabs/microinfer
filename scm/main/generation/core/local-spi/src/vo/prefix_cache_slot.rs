use std::sync::Arc;

use microinfer_generation_lib::PrefixCacheEntry;
use microinfer_prefix_cache_api::PrefixCache;

/// Opaque handle to a [`PrefixCache`] instance storing [`PrefixCacheEntry`] values.
#[derive(Clone)]
pub struct PrefixCacheSlot(pub(crate) Arc<dyn PrefixCache<PrefixCacheEntry>>);

impl PrefixCacheSlot {
    /// Wrap a [`PrefixCache`] implementation into a [`PrefixCacheSlot`].
    pub fn from_cache<C: PrefixCache<PrefixCacheEntry> + 'static>(cache: C) -> Self {
        Self(Arc::new(cache))
    }
}
