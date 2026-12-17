use microinfer_prefix_cache_api::{PrefixCache, PrefixCacheBuilder, PrefixCacheSvc};

use super::super::builder::StdPrefixCacheBuilder;

/// Standard [`PrefixCacheSvc`] implementation.
pub struct StdPrefixCacheSvc;

impl PrefixCacheSvc for StdPrefixCacheSvc {
    fn builder<V: Send + Sync + 'static, C: PrefixCache<V>>(
        cache: C,
    ) -> impl PrefixCacheBuilder<V, PrefixCache = C> {
        StdPrefixCacheBuilder::from(cache)
    }
}
