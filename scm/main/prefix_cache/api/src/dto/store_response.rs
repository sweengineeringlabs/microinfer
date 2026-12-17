/// Response DTO for [`PrefixCache::store`](crate::PrefixCache::store).
///
/// ```compile_fail
/// use microinfer_prefix_cache_api::StorePrefixCacheResponse;
/// let _ = StorePrefixCacheResponse { stored: true };
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorePrefixCacheResponse {
    stored: bool,
}

impl StorePrefixCacheResponse {
    /// Construct a [`StorePrefixCacheResponse`].
    pub fn new(stored: bool) -> Self {
        Self { stored }
    }

    /// Whether the entry was stored.
    pub fn stored(&self) -> bool {
        self.stored
    }
}
