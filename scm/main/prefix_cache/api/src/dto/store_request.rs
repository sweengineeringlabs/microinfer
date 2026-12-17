use std::sync::Mutex;

/// Request DTO for [`PrefixCache::store`](crate::PrefixCache::store).
#[derive(Debug)]
pub struct StorePrefixCacheRequest<V> {
    tokens: Vec<u32>,
    value: Mutex<Option<V>>,
}

impl<V> StorePrefixCacheRequest<V> {
    /// Construct a [`StorePrefixCacheRequest`].
    pub fn new(tokens: Vec<u32>, value: V) -> Self {
        Self {
            tokens,
            value: Mutex::new(Some(value)),
        }
    }

    /// Token sequence key.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Stored value slot.
    pub fn value(&self) -> &Mutex<Option<V>> {
        &self.value
    }
}
