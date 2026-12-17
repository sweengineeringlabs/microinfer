use std::marker::PhantomData;

use microinfer_prefix_cache_api::{
    BuilderError, PrefixCache, PrefixCacheBuilder, PrefixCacheSvc,
};

use super::super::svc::SpiPrefixCacheSvc;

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
    type PrefixCache = C;
    type WithPrefixCache<C2: PrefixCache<V>> = SpiPrefixCacheBuilder<V, C2>;

    fn with_prefix_cache<C2: PrefixCache<V>>(self, cache: C2) -> Self::WithPrefixCache<C2> {
        SpiPrefixCacheBuilder(cache, PhantomData)
    }

    fn build(self) -> Result<impl PrefixCacheSvc, BuilderError> {
        Ok(SpiPrefixCacheSvc)
    }
}
