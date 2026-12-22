/// Domain-local cached KV/SSM prefix snapshot entry referencing a non-zero snapshot ID.
///
/// ```compile_fail,E0451
/// let _ = microinfer_generation_api::PrefixCacheEntry { handle_id: 1, token_len: 1 };
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixCacheEntry {
    handle_id: u64,
    token_len: usize,
}

impl PrefixCacheEntry {
    /// Validate and create a cached prefix entry from a non-zero snapshot handle ID and token length.
    pub fn try_new(handle_id: u64, token_len: usize) -> Result<Self, String> {
        if handle_id == 0 {
            return Err("prefix cache entry handle_id must be non-zero".to_string());
        }
        Ok(Self {
            handle_id,
            token_len,
        })
    }

    /// Return the opaque non-zero prefix snapshot handle ID.
    pub fn handle_id(&self) -> u64 {
        self.handle_id
    }

    /// Return the number of tokens covered by this prefix snapshot.
    pub fn token_len(&self) -> usize {
        self.token_len
    }
}
