use std::sync::Mutex;

use microinfer_prefix_cache_api::{
    PrefixCache, PrefixCacheError, StorePrefixCacheRequest, StorePrefixCacheResponse,
    TakeLongestPrefixPrefixCacheRequest, TakeLongestPrefixPrefixCacheResponse,
};

struct MockCache(Mutex<Option<(Vec<u32>, u32)>>);

impl PrefixCache<u32> for MockCache {
    fn take_longest_prefix(
        &self,
        req: TakeLongestPrefixPrefixCacheRequest<'_>,
    ) -> Result<TakeLongestPrefixPrefixCacheResponse<u32>, PrefixCacheError> {
        if req.tokens().is_empty() {
            return Err(PrefixCacheError::InvalidConfig("empty tokens".into()));
        }
        let hit = self.0.lock().ok().and_then(|mut g| g.take());
        Ok(TakeLongestPrefixPrefixCacheResponse::new(hit))
    }
    fn store(
        &self,
        req: StorePrefixCacheRequest<u32>,
    ) -> Result<StorePrefixCacheResponse, PrefixCacheError> {
        if req.tokens().is_empty() {
            return Err(PrefixCacheError::InvalidConfig("empty tokens".into()));
        }
        let Some(value) = req.value().lock().ok().and_then(|mut g| g.take()) else {
            return Ok(StorePrefixCacheResponse::new(false));
        };
        if let Ok(mut g) = self.0.lock() {
            *g = Some((req.tokens().to_vec(), value));
        }
        Ok(StorePrefixCacheResponse::new(true))
    }
    fn capacity(&self) -> usize {
        1
    }
    fn len(&self) -> usize {
        self.0.lock().map(|g| usize::from(g.is_some())).unwrap_or(0)
    }
    fn clear(&self) {
        if let Ok(mut g) = self.0.lock() {
            *g = None;
        }
    }
}

#[test]
fn test_take_longest_prefix_happy() {
    let c = MockCache(Mutex::new(None));
    assert!(c.store(StorePrefixCacheRequest::new(vec![1, 2], 7)).unwrap().stored());
    let hit = c
        .take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[1, 2, 3]))
        .unwrap();
    assert_eq!(hit.entry().lock().unwrap().take(), Some((vec![1, 2], 7)));
}

#[test]
fn test_take_longest_prefix_error() {
    let c = MockCache(Mutex::new(None));
    assert!(c.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[])).is_err());
}

#[test]
fn test_take_longest_prefix_edge() {
    let c = MockCache(Mutex::new(None));
    let hit = c
        .take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[1]))
        .unwrap();
    assert!(hit.entry().lock().unwrap().take().is_none());
}

#[test]
fn test_store_happy() {
    let c = MockCache(Mutex::new(None));
    assert!(c.store(StorePrefixCacheRequest::new(vec![1], 10)).unwrap().stored());
    assert_eq!(c.len(), 1);
}

#[test]
fn test_store_error() {
    let c = MockCache(Mutex::new(None));
    assert!(c.store(StorePrefixCacheRequest::new(vec![], 0)).is_err());
}

#[test]
fn test_store_edge() {
    let c = MockCache(Mutex::new(None));
    c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap();
    c.store(StorePrefixCacheRequest::new(vec![2], 2)).unwrap();
    let hit = c
        .take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[2]))
        .unwrap();
    assert_eq!(hit.entry().lock().unwrap().take(), Some((vec![2], 2)));
}

#[test]
fn test_capacity_happy() {
    assert_eq!(MockCache(Mutex::new(None)).capacity(), 1);
}

#[test]
fn test_capacity_error() {
    assert_ne!(MockCache(Mutex::new(None)).capacity(), 0);
}

#[test]
fn test_capacity_edge() {
    assert_eq!(MockCache(Mutex::new(None)).capacity(), 1);
}

#[test]
fn test_len_happy() {
    let c = MockCache(Mutex::new(None));
    c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap();
    assert_eq!(c.len(), 1);
}

#[test]
fn test_len_error() {
    assert_eq!(MockCache(Mutex::new(None)).len(), 0);
}

#[test]
fn test_len_edge() {
    let c = MockCache(Mutex::new(None));
    c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap();
    c.clear();
    assert_eq!(c.len(), 0);
}

#[test]
fn test_is_empty_happy() {
    assert!(MockCache(Mutex::new(None)).is_empty());
}

#[test]
fn test_is_empty_error() {
    let c = MockCache(Mutex::new(None));
    c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap();
    assert!(!c.is_empty());
}

#[test]
fn test_is_empty_edge() {
    let c = MockCache(Mutex::new(None));
    c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap();
    c.clear();
    assert!(c.is_empty());
}

#[test]
fn test_clear_happy() {
    let c = MockCache(Mutex::new(None));
    c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap();
    c.clear();
    assert!(c.is_empty());
}

#[test]
fn test_clear_error() {
    let c = MockCache(Mutex::new(None));
    c.clear();
    assert!(c.is_empty());
}

#[test]
fn test_clear_edge() {
    let c = MockCache(Mutex::new(None));
    c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap();
    c.clear();
    c.clear();
    assert_eq!(c.len(), 0);
}
