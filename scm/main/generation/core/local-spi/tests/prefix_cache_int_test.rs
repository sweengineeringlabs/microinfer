use llmmodel_spi::layers::KVCache;
use microinfer_generation_lib::PrefixCacheEntry;
use microinfer_generation_spi::PrefixCacheSlot;
use microinfer_prefix_cache_api::{
    PrefixCache, PrefixCacheError, StorePrefixCacheRequest, StorePrefixCacheResponse,
    TakeLongestPrefixPrefixCacheRequest, TakeLongestPrefixPrefixCacheResponse,
};

struct StubCache;
impl PrefixCache<PrefixCacheEntry> for StubCache {
    fn take_longest_prefix(
        &self,
        req: TakeLongestPrefixPrefixCacheRequest<'_>,
    ) -> Result<TakeLongestPrefixPrefixCacheResponse<PrefixCacheEntry>, PrefixCacheError> {
        if req.tokens().is_empty() {
            return Err(PrefixCacheError::InvalidConfig("empty".into()));
        }
        Ok(TakeLongestPrefixPrefixCacheResponse::new(None))
    }
    fn store(
        &self,
        req: StorePrefixCacheRequest<PrefixCacheEntry>,
    ) -> Result<StorePrefixCacheResponse, PrefixCacheError> {
        if req.tokens().is_empty() {
            return Err(PrefixCacheError::InvalidConfig("empty".into()));
        }
        Ok(StorePrefixCacheResponse::new(true))
    }
    fn capacity(&self) -> usize {
        1
    }
    fn len(&self) -> usize {
        0
    }
    fn clear(&self) {}
}

#[test]
fn test_take_longest_prefix_int_happy() {
    let slot = PrefixCacheSlot::from_cache(StubCache);
    assert!(
        slot.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[1]))
            .unwrap()
            .entry()
            .lock()
            .unwrap()
            .take()
            .is_none()
    );
}

#[test]
fn test_take_longest_prefix_int_error() {
    let slot = PrefixCacheSlot::from_cache(StubCache);
    assert!(
        slot.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[]))
            .is_err()
    );
}

#[test]
fn test_take_longest_prefix_int_edge() {
    let slot = PrefixCacheSlot::from_cache(StubCache);
    assert!(
        slot.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[42]))
            .is_ok()
    );
}

#[test]
fn test_store_int_happy() {
    let slot = PrefixCacheSlot::from_cache(StubCache);
    let entry = PrefixCacheEntry::new(KVCache::new(0, 1, 1, 1), None);
    assert!(slot.store(StorePrefixCacheRequest::new(vec![1], entry)).unwrap().stored());
}

#[test]
fn test_store_int_error() {
    let slot = PrefixCacheSlot::from_cache(StubCache);
    let entry = PrefixCacheEntry::new(KVCache::new(0, 1, 1, 1), None);
    assert!(slot.store(StorePrefixCacheRequest::new(vec![], entry)).is_err());
}

#[test]
fn test_store_int_edge() {
    let slot = PrefixCacheSlot::from_cache(StubCache);
    let entry = PrefixCacheEntry::new(KVCache::new(0, 1, 1, 1), None);
    assert!(slot.store(StorePrefixCacheRequest::new(vec![2], entry)).is_ok());
}

#[test]
fn test_capacity_int() {
    assert_eq!(PrefixCacheSlot::from_cache(StubCache).capacity(), 1);
}

#[test]
fn test_len_int() {
    assert_eq!(PrefixCacheSlot::from_cache(StubCache).len(), 0);
}

#[test]
fn test_is_empty_int() {
    assert!(PrefixCacheSlot::from_cache(StubCache).is_empty());
}

#[test]
fn test_clear_int() {
    PrefixCacheSlot::from_cache(StubCache).clear();
}
