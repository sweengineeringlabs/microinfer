use std::marker::PhantomData;

use microinfer_prefix_cache_api::{PrefixCache, PrefixCacheBuilder};

/// Standard [`PrefixCacheBuilder`] implementation.
pub(crate) struct SpiPrefixCacheBuilder<V: Send + Sync, C: PrefixCache<V>>(C, PhantomData<fn() -> V>);

impl<V: Send + Sync + 'static, C: PrefixCache<V>> From<C> for SpiPrefixCacheBuilder<V, C> {
    fn from(cache: C) -> Self {
        Self(cache, PhantomData)
    }
}

impl<V: Send + Sync + 'static, C: PrefixCache<V>> PrefixCacheBuilder<V>
    for SpiPrefixCacheBuilder<V, C>
{
    fn build(self) -> impl PrefixCache<V> {
        self.0
    }
}
