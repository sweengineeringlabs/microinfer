use microinfer_prefix_cache_api::PrefixCache;
use microinfer_prefix_cache_spi::SpiPrefixCache;

/// Entry point for opening [`PrefixCache`] instances.
pub struct PrefixCacheHandler;

impl PrefixCacheHandler {
    /// Open an in-memory LRU [`PrefixCache`] with the given slot capacity.
    pub fn open_in_memory<V: Send + Sync + 'static>(capacity: usize) -> impl PrefixCache<V> + Clone {
        SpiPrefixCache::from(capacity)
    }
}
