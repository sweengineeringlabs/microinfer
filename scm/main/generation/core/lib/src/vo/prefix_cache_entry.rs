use llmmodel_layers::{KVCache, RecurrentSnapshot};

/// Cached KV + recurrent state from a previous turn for prefix reuse.
pub struct PrefixCacheEntry {
    cache: KVCache,
    prompt_snapshot: Option<RecurrentSnapshot>,
}

impl PrefixCacheEntry {
    /// Create a cached prefix entry from KV cache and optional recurrent snapshot.
    pub fn new(cache: KVCache, prompt_snapshot: Option<RecurrentSnapshot>) -> Self {
        Self {
            cache,
            prompt_snapshot,
        }
    }

    /// Consume the entry into `(cache, prompt_snapshot)`.
    pub fn into_parts(self) -> (KVCache, Option<RecurrentSnapshot>) {
        (self.cache, self.prompt_snapshot)
    }
}
