use llmodel_llmodel_lib::layers::KVCache;
use llmtensor_tensor_api::pool::PoolOps;
use llmtensor_tensor_handler::TensorHandler;
use microinfer_generation_lib::PrefixCacheEntry;
use microinfer_generation_spi::PrefixCacheSlot;
use microinfer_prefix_cache_api::{
    PrefixCache, PrefixCacheError, StorePrefixCacheRequest, StorePrefixCacheResponse,
    TakeLongestPrefixPrefixCacheRequest, TakeLongestPrefixPrefixCacheResponse,
};

struct DummyPool;
impl PoolOps for DummyPool {
    fn len(&self) -> usize { 0 }
    fn is_empty(&self) -> bool { true }
}

fn make_cache<T: llmtensor_tensor_api::tensor_ops::TensorOps>(seed: &T) -> KVCache<T> {
    KVCache::new(seed, 0, 1, 1, 1).unwrap()
}

struct StubCache<T>(std::marker::PhantomData<T>);
fn stub_slot<T: llmtensor_tensor_api::tensor_ops::TensorOps + 'static>(_: &T) -> PrefixCacheSlot<T> {
    PrefixCacheSlot::from_cache(StubCache::<T>(std::marker::PhantomData))
}
impl<T: llmtensor_tensor_api::tensor_ops::TensorOps> PrefixCache<PrefixCacheEntry<T>> for StubCache<T> {
    fn take_longest_prefix(
        &self,
        req: TakeLongestPrefixPrefixCacheRequest<'_>,
    ) -> Result<TakeLongestPrefixPrefixCacheResponse<PrefixCacheEntry<T>>, PrefixCacheError> {
        if req.tokens().is_empty() {
            return Err(PrefixCacheError::InvalidConfig("empty".into()));
        }
        Ok(TakeLongestPrefixPrefixCacheResponse::new(None))
    }
    fn store(
        &self,
        req: StorePrefixCacheRequest<PrefixCacheEntry<T>>,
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
    let slot = stub_slot(&TensorHandler::open(DummyPool).unwrap());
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
    let slot = stub_slot(&TensorHandler::open(DummyPool).unwrap());
    assert!(
        slot.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[]))
            .is_err()
    );
}

#[test]
fn test_take_longest_prefix_int_edge() {
    let slot = stub_slot(&TensorHandler::open(DummyPool).unwrap());
    assert!(
        slot.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[42]))
            .is_ok()
    );
}

#[test]
fn test_store_int_happy() {
    let slot = stub_slot(&TensorHandler::open(DummyPool).unwrap());
    let entry = PrefixCacheEntry::new(make_cache(&TensorHandler::open(DummyPool).unwrap()), None);
    assert!(slot.store(StorePrefixCacheRequest::new(vec![1], entry)).unwrap().stored());
}

#[test]
fn test_store_int_error() {
    let slot = stub_slot(&TensorHandler::open(DummyPool).unwrap());
    let entry = PrefixCacheEntry::new(make_cache(&TensorHandler::open(DummyPool).unwrap()), None);
    assert!(slot.store(StorePrefixCacheRequest::new(vec![], entry)).is_err());
}

#[test]
fn test_store_int_edge() {
    let slot = stub_slot(&TensorHandler::open(DummyPool).unwrap());
    let entry = PrefixCacheEntry::new(make_cache(&TensorHandler::open(DummyPool).unwrap()), None);
    assert!(slot.store(StorePrefixCacheRequest::new(vec![2], entry)).is_ok());
}

#[test]
fn test_capacity_int() {
    assert_eq!(stub_slot(&TensorHandler::open(DummyPool).unwrap()).capacity(), 1);
}

#[test]
fn test_len_int() {
    assert_eq!(stub_slot(&TensorHandler::open(DummyPool).unwrap()).len(), 0);
}

#[test]
fn test_is_empty_int() {
    assert!(stub_slot(&TensorHandler::open(DummyPool).unwrap()).is_empty());
}

#[test]
fn test_clear_int() {
    stub_slot(&TensorHandler::open(DummyPool).unwrap()).clear();
}
