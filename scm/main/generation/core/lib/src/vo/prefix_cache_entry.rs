use llmodel_model_api::PrefixHandle;

/// Cached KV + recurrent state snapshot handle from a previous turn for prefix reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixCacheEntry {
    prefix: PrefixHandle,
    token_len: usize,
}

impl PrefixCacheEntry {
    /// Create a cached prefix entry from a model engine [`PrefixHandle`] and its token length.
    pub fn new(prefix: PrefixHandle, token_len: usize) -> Self {
        Self { prefix, token_len }
    }

    /// Return the opaque [`PrefixHandle`].
    pub fn prefix(&self) -> PrefixHandle {
        self.prefix
    }

    /// Return the number of tokens covered by this prefix snapshot.
    pub fn token_len(&self) -> usize {
        self.token_len
    }
}
