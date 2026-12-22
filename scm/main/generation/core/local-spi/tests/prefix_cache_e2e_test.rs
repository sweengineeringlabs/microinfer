use llmodel_model_api::PrefixHandle;
use microinfer_generation_lib::PrefixCacheEntry;
use microinfer_generation_spi::PrefixCacheSlot;
use microinfer_prefix_cache_api::{
    PrefixCache, PrefixCacheError, StorePrefixCacheRequest, StorePrefixCacheResponse,
    TakeLongestPrefixPrefixCacheRequest, TakeLongestPrefixPrefixCacheResponse,
};

struct StubCache;

fn stub_slot() -> PrefixCacheSlot {
    PrefixCacheSlot::from_cache(StubCache)
}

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

fn sample_entry() -> PrefixCacheEntry {
    PrefixCacheEntry::new(PrefixHandle::try_new(1).unwrap(), 1)
}

#[test]
fn test_take_longest_prefix_e2e_happy() {
    let slot = stub_slot();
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
fn test_take_longest_prefix_e2e_error() {
    let slot = stub_slot();
    assert!(
        slot.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[]))
            .is_err()
    );
}

#[test]
fn test_take_longest_prefix_e2e_edge() {
    let slot = stub_slot();
    assert!(
        slot.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[42]))
            .is_ok()
    );
}

#[test]
fn test_store_e2e_happy() {
    let slot = stub_slot();
    assert!(slot.store(StorePrefixCacheRequest::new(vec![1], sample_entry())).unwrap().stored());
}

#[test]
fn test_store_e2e_error() {
    let slot = stub_slot();
    assert!(slot.store(StorePrefixCacheRequest::new(vec![], sample_entry())).is_err());
}

#[test]
fn test_store_e2e_edge() {
    let slot = stub_slot();
    assert!(slot.store(StorePrefixCacheRequest::new(vec![2], sample_entry())).is_ok());
}

#[test]
fn test_capacity_e2e() {
    assert_eq!(stub_slot().capacity(), 1);
}

#[test]
fn test_len_e2e() {
    assert_eq!(stub_slot().len(), 0);
}

#[test]
fn test_is_empty_e2e() {
    assert!(stub_slot().is_empty());
}

#[test]
fn test_clear_e2e() {
    stub_slot().clear();
}
