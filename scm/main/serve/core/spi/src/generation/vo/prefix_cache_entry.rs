use llmmodel_layers::{KVCache, RecurrentSnapshot};

/// Cached KV + recurrent state from the previous turn for zero-copy prefix reuse.
pub struct PrefixCacheEntry {
    tokens: Vec<u32>,
    cache: KVCache,
    prompt_snapshot: Option<RecurrentSnapshot>,
}

impl PrefixCacheEntry {
    /// Create a cached prefix entry from tokens, KV cache, and optional recurrent snapshot.
    pub fn new(
        tokens: Vec<u32>,
        cache: KVCache,
        prompt_snapshot: Option<RecurrentSnapshot>,
    ) -> Self {
        Self {
            tokens,
            cache,
            prompt_snapshot,
        }
    }

    /// Cached token prefix.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Consume the entry into `(tokens, cache, prompt_snapshot)`.
    pub fn into_parts(self) -> (Vec<u32>, KVCache, Option<RecurrentSnapshot>) {
        (self.tokens, self.cache, self.prompt_snapshot)
    }

    /// Mutable access to the cached KV cache and optional recurrent snapshot.
    pub fn cache_mut(&mut self) -> (&[u32], &mut KVCache, Option<&RecurrentSnapshot>) {
        (&self.tokens, &mut self.cache, self.prompt_snapshot.as_ref())
    }
}

/// Shared single-slot prefix cache owned by `DefaultModel`.
pub type SharedPrefixCache = std::sync::Arc<std::sync::Mutex<Option<PrefixCacheEntry>>>;
