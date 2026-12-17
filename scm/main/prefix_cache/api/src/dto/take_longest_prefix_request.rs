/// Request DTO for [`PrefixCache::take_longest_prefix`](crate::PrefixCache::take_longest_prefix).
#[derive(Debug)]
pub struct TakeLongestPrefixPrefixCacheRequest<'a> {
    tokens: &'a [u32],
}

impl<'a> TakeLongestPrefixPrefixCacheRequest<'a> {
    /// Construct a [`TakeLongestPrefixPrefixCacheRequest`].
    pub fn new(tokens: &'a [u32]) -> Self {
        Self { tokens }
    }

    /// Token slice to match against cached prefixes.
    pub fn tokens(&self) -> &[u32] {
        self.tokens
    }
}
