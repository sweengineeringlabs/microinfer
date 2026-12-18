use llmtensor_tensor_api::tensor_ops::TensorOps;
use microinfer_generation_lib::PrefixCacheEntry;
use microinfer_prefix_cache_api::{
    PrefixCache, PrefixCacheError, StorePrefixCacheRequest, StorePrefixCacheResponse,
    TakeLongestPrefixPrefixCacheRequest, TakeLongestPrefixPrefixCacheResponse,
};

use crate::vo::PrefixCacheSlot;

impl<T: TensorOps> PrefixCache<PrefixCacheEntry<T>> for PrefixCacheSlot<T> {
    fn take_longest_prefix(
        &self,
        req: TakeLongestPrefixPrefixCacheRequest<'_>,
    ) -> Result<TakeLongestPrefixPrefixCacheResponse<PrefixCacheEntry<T>>, PrefixCacheError> {
        self.0.take_longest_prefix(req)
    }

    fn store(
        &self,
        req: StorePrefixCacheRequest<PrefixCacheEntry<T>>,
    ) -> Result<StorePrefixCacheResponse, PrefixCacheError> {
        self.0.store(req)
    }

    fn capacity(&self) -> usize {
        self.0.capacity()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn clear(&self) {
        self.0.clear()
    }
}
