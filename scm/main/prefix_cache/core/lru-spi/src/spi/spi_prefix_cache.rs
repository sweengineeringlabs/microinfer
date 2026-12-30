use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use microinfer_prefix_cache_api::{
    PrefixCache, PrefixCacheError, StorePrefixCacheRequest, StorePrefixCacheResponse,
    TakeLongestPrefixPrefixCacheRequest, TakeLongestPrefixPrefixCacheResponse,
};

/// Bounded in-memory LRU token-prefix cache.
pub struct SpiPrefixCache<V: Send + Sync> {
    capacity: usize,
    entries: Arc<Mutex<VecDeque<(Vec<u32>, V)>>>,
}

impl<V: Send + Sync> Clone for SpiPrefixCache<V> {
    fn clone(&self) -> Self {
        Self {
            capacity: self.capacity,
            entries: Arc::clone(&self.entries),
        }
    }
}

impl<V: Send + Sync> Default for SpiPrefixCache<V> {
    fn default() -> Self {
        Self::from(1)
    }
}

impl<V: Send + Sync> From<usize> for SpiPrefixCache<V> {
    fn from(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Arc::new(Mutex::new(VecDeque::with_capacity(capacity.max(1)))),
        }
    }
}

impl<V: Send + Sync> PrefixCache<V> for SpiPrefixCache<V> {
    fn take_longest_prefix(
        &self,
        req: TakeLongestPrefixPrefixCacheRequest<'_>,
    ) -> Result<TakeLongestPrefixPrefixCacheResponse<V>, PrefixCacheError> {
        let tokens = req.tokens();
        if tokens.is_empty() {
            return Err(PrefixCacheError::InvalidConfig(
                "cannot lookup prefix for empty token slice".into(),
            ));
        }
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| PrefixCacheError::InvalidConfig("prefix cache mutex poisoned".into()))?;
        let mut best_idx: Option<usize> = None;
        let mut best_lcp = 0usize;
        for (idx, (entry_tokens, _)) in guard.iter().enumerate() {
            let lcp = entry_tokens
                .iter()
                .zip(tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if lcp > best_lcp {
                best_lcp = lcp;
                best_idx = Some(idx);
            }
        }
        Ok(TakeLongestPrefixPrefixCacheResponse::new(
            best_idx.and_then(|idx| guard.remove(idx)),
        ))
    }

    fn store(
        &self,
        req: StorePrefixCacheRequest<V>,
    ) -> Result<StorePrefixCacheResponse, PrefixCacheError> {
        let tokens = req.tokens();
        if tokens.is_empty() {
            return Err(PrefixCacheError::InvalidConfig(
                "cannot store empty token prefix".into(),
            ));
        }
        let Some(value) = req.value().lock().ok().and_then(|mut g| g.take()) else {
            return Ok(StorePrefixCacheResponse::new(false));
        };
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| PrefixCacheError::InvalidConfig("prefix cache mutex poisoned".into()))?;
        let mut recycled = if let Some(pos) = guard.iter().position(|(t, _)| t.as_slice() == tokens) {
            guard.remove(pos).map(|(v, _)| v).unwrap_or_default()
        } else if guard.len() >= self.capacity {
            guard.pop_front().map(|(v, _)| v).unwrap_or_default()
        } else {
            Vec::new()
        };
        while guard.len() >= self.capacity {
            guard.pop_front();
        }
        recycled.clear();
        recycled.extend_from_slice(tokens);
        guard.push_back((recycled, value));
        Ok(StorePrefixCacheResponse::new(true))
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn len(&self) -> usize {
        self.entries.lock().map(|g| g.len()).unwrap_or(0)
    }

    fn clear(&self) {
        if let Ok(mut guard) = self.entries.lock() {
            guard.clear();
        }
    }
}
