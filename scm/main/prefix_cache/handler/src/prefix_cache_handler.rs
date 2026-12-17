use microinfer_prefix_cache_api::{BuilderError, PrefixCache, PrefixCacheBuilder, PrefixCacheSvc};
use microinfer_prefix_cache_spi::{SpiPrefixCache, SpiPrefixCacheSvc};

/// Entry point for opening and assembling [`PrefixCacheSvc`] instances.
pub struct PrefixCacheHandler;

impl PrefixCacheHandler {
    /// Open an in-memory LRU [`PrefixCache`] with the given slot capacity.
    pub fn open_in_memory<V: Send + Sync + 'static>(capacity: usize) -> impl PrefixCache<V> + Clone {
        SpiPrefixCache::from(capacity)
    }

    /// Assemble a [`PrefixCacheSvc`] from a [`PrefixCache`] implementation.
    pub fn build_service<V: Send + Sync + 'static, C: PrefixCache<V>>(
        cache: C,
    ) -> Result<impl PrefixCacheSvc, BuilderError> {
        SpiPrefixCacheSvc::builder(cache).build()
    }
}
