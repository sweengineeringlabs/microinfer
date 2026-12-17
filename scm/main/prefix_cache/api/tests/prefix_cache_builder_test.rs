use std::marker::PhantomData;

use microinfer_prefix_cache_api::{
    BuilderError, PrefixCache, PrefixCacheBuilder, PrefixCacheError, PrefixCacheSvc,
    StorePrefixCacheRequest, StorePrefixCacheResponse, TakeLongestPrefixPrefixCacheRequest,
    TakeLongestPrefixPrefixCacheResponse,
};

struct StubCache(usize);
impl PrefixCache<u32> for StubCache {
    fn take_longest_prefix(
        &self,
        _req: TakeLongestPrefixPrefixCacheRequest<'_>,
    ) -> Result<TakeLongestPrefixPrefixCacheResponse<u32>, PrefixCacheError> {
        Ok(TakeLongestPrefixPrefixCacheResponse::new(None))
    }
    fn store(
        &self,
        _req: StorePrefixCacheRequest<u32>,
    ) -> Result<StorePrefixCacheResponse, PrefixCacheError> {
        Ok(StorePrefixCacheResponse::new(false))
    }
    fn capacity(&self) -> usize {
        self.0
    }
    fn len(&self) -> usize {
        0
    }
    fn clear(&self) {}
}

struct MockSvc;
impl PrefixCacheSvc for MockSvc {
    fn builder<V: Send + Sync + 'static, C: PrefixCache<V>>(
        cache: C,
    ) -> impl PrefixCacheBuilder<V, PrefixCache = C> {
        MockBuilder(cache, PhantomData)
    }
}

struct MockBuilder<V: Send + Sync, C: PrefixCache<V>>(C, PhantomData<fn() -> V>);
impl<V: Send + Sync + 'static, C: PrefixCache<V>> PrefixCacheBuilder<V> for MockBuilder<V, C> {
    type PrefixCache = C;
    type WithPrefixCache<C2: PrefixCache<V>> = MockBuilder<V, C2>;
    fn with_prefix_cache<C2: PrefixCache<V>>(self, cache: C2) -> Self::WithPrefixCache<C2> {
        MockBuilder(cache, PhantomData)
    }
    fn build(self) -> Result<impl PrefixCacheSvc, BuilderError> {
        if self.0.capacity() == 0 {
            return Err(BuilderError::InvalidConfig("zero capacity".into()));
        }
        Ok(MockSvc)
    }
}

#[test]
fn test_with_prefix_cache_happy() {
    let b = MockSvc::builder(StubCache(1)).with_prefix_cache(StubCache(4));
    assert!(b.build().is_ok());
}

#[test]
fn test_with_prefix_cache_error() {
    let b = MockSvc::builder(StubCache(1)).with_prefix_cache(StubCache(0));
    assert!(b.build().is_err());
}

#[test]
fn test_with_prefix_cache_edge() {
    let b = MockSvc::builder(StubCache(1)).with_prefix_cache(StubCache(1));
    assert!(b.build().is_ok());
}

#[test]
fn test_build_happy() {
    assert!(MockSvc::builder(StubCache(4)).build().is_ok());
}

#[test]
fn test_build_error() {
    assert!(MockSvc::builder(StubCache(0)).build().is_err());
}

#[test]
fn test_build_edge() {
    assert!(MockSvc::builder(StubCache(1)).build().is_ok());
}
