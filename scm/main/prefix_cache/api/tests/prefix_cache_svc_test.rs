use std::marker::PhantomData;

use microinfer_prefix_cache_api::{
    PrefixCache, PrefixCacheBuilder, PrefixCacheError, PrefixCacheSvc, StorePrefixCacheRequest,
    StorePrefixCacheResponse, TakeLongestPrefixPrefixCacheRequest,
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
    fn builder<V: Send + Sync + 'static, C: PrefixCache<V> + 'static>(
        cache: C,
    ) -> impl PrefixCacheBuilder<V> {
        MockBuilder(cache, PhantomData)
    }
}

struct MockBuilder<V: Send + Sync, C: PrefixCache<V>>(C, PhantomData<fn() -> V>);
impl<V: Send + Sync + 'static, C: PrefixCache<V>> PrefixCacheBuilder<V> for MockBuilder<V, C> {
    fn build(self) -> impl PrefixCache<V> {
        self.0
    }
}

#[test]
fn test_builder_happy() {
    let built = MockSvc::builder(StubCache(2)).build();
    assert_eq!(built.capacity(), 2);
}

#[test]
fn test_builder_error() {
    let built = MockSvc::builder(StubCache(0)).build();
    assert_eq!(built.capacity(), 0);
}

#[test]
fn test_builder_edge() {
    let built = MockSvc::builder(StubCache(1)).build();
    assert!(built.is_empty());
}
