use microinfer_prefix_cache_api::{PrefixCache, PrefixCacheBuilder, PrefixCacheSvc};

use super::super::builder::SpiPrefixCacheBuilder;

/// Standard [`PrefixCacheSvc`] implementation.
pub struct SpiPrefixCacheSvc;

impl PrefixCacheSvc for SpiPrefixCacheSvc {
    fn builder<V: Send + Sync + 'static, C: PrefixCache<V>>(
        cache: C,
    ) -> impl PrefixCacheBuilder<V, PrefixCache = C> {
        SpiPrefixCacheBuilder::from(cache)
    }
}
