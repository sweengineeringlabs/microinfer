use std::sync::Mutex;

/// Response DTO for [`PrefixCache::take_longest_prefix`](crate::PrefixCache::take_longest_prefix).
///
/// ```compile_fail
/// use microinfer_prefix_cache_api::TakeLongestPrefixPrefixCacheResponse;
/// let _ = TakeLongestPrefixPrefixCacheResponse::<u32> { entry: std::sync::Mutex::new(None) };
/// ```
#[derive(Debug)]
pub struct TakeLongestPrefixPrefixCacheResponse<V> {
    entry: Mutex<Option<(Vec<u32>, V)>>,
}

impl<V> TakeLongestPrefixPrefixCacheResponse<V> {
    /// Construct a [`TakeLongestPrefixPrefixCacheResponse`].
    pub fn new(entry: Option<(Vec<u32>, V)>) -> Self {
        Self {
            entry: Mutex::new(entry),
        }
    }

    /// Matched `(tokens, value)` entry slot.
    pub fn entry(&self) -> &Mutex<Option<(Vec<u32>, V)>> {
        &self.entry
    }
}
