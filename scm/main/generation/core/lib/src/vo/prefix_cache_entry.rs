use llmodel_llmodel_lib::layers::{KVCache, RecurrentSnapshot};
use llmtensor_tensor_api::tensor_ops::TensorOps;

/// Cached KV + recurrent state from a previous turn for prefix reuse.
pub struct PrefixCacheEntry<T: TensorOps> {
    cache: KVCache<T>,
    prompt_snapshot: Option<RecurrentSnapshot>,
}

impl<T: TensorOps> PrefixCacheEntry<T> {
    /// Create a cached prefix entry from KV cache and optional recurrent snapshot.
    pub fn new(cache: KVCache<T>, prompt_snapshot: Option<RecurrentSnapshot>) -> Self {
        Self {
            cache,
            prompt_snapshot,
        }
    }

    /// Consume the entry into `(cache, prompt_snapshot)`.
    pub fn into_parts(self) -> (KVCache<T>, Option<RecurrentSnapshot>) {
        (self.cache, self.prompt_snapshot)
    }
}
