use crate::dto::{
    StorePrefixCacheRequest, StorePrefixCacheResponse, TakeLongestPrefixPrefixCacheRequest,
    TakeLongestPrefixPrefixCacheResponse,
};
use crate::error::PrefixCacheError;

/// Token-prefix cache egress contract with explicit capacity and eviction semantics.
pub trait PrefixCache<V: Send + Sync>: Send + Sync {
    /// Take the cached entry with the longest matching token prefix for the request tokens.
    fn take_longest_prefix(
        &self,
        req: TakeLongestPrefixPrefixCacheRequest<'_>,
    ) -> Result<TakeLongestPrefixPrefixCacheResponse<V>, PrefixCacheError>;

    /// Store a cached entry, evicting the least-recently-used entry if full.
    fn store(
        &self,
        req: StorePrefixCacheRequest<V>,
    ) -> Result<StorePrefixCacheResponse, PrefixCacheError>;

    /// Configured maximum number of cached entries.
    fn capacity(&self) -> usize;

    /// Current number of cached entries.
    fn len(&self) -> usize;

    /// Whether the cache is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remove all cached entries.
    fn clear(&self);
}
