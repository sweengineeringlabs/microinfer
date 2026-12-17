use microinfer_prefix_cache_api::{
    PrefixCache, StorePrefixCacheRequest, TakeLongestPrefixPrefixCacheRequest,
};
use microinfer_prefix_cache_std::StdPrefixCache;

#[test]
fn test_take_longest_prefix_e2e_happy() {
    let c = StdPrefixCache::from(2);
    c.store(StorePrefixCacheRequest::new(vec![1, 2], 10)).unwrap();
    c.store(StorePrefixCacheRequest::new(vec![1, 2, 3], 20)).unwrap();
    let hit = c
        .take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[1, 2, 3, 4]))
        .unwrap();
    assert_eq!(hit.entry().lock().unwrap().take(), Some((vec![1, 2, 3], 20)));
}

#[test]
fn test_take_longest_prefix_e2e_error() {
    let c = StdPrefixCache::<u32>::from(2);
    assert!(c.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[])).is_err());
}

#[test]
fn test_take_longest_prefix_e2e_edge() {
    let c = StdPrefixCache::<u32>::from(1);
    let hit = c
        .take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[99]))
        .unwrap();
    assert!(hit.entry().lock().unwrap().take().is_none());
}

#[test]
fn test_store_e2e_happy() {
    let c = StdPrefixCache::from(2);
    assert!(c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap().stored());
    assert_eq!(c.len(), 1);
}

#[test]
fn test_store_e2e_error() {
    let c = StdPrefixCache::from(2);
    assert!(c.store(StorePrefixCacheRequest::new(vec![], 1)).is_err());
}

#[test]
fn test_store_e2e_edge() {
    let c = StdPrefixCache::from(2);
    c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap();
    c.store(StorePrefixCacheRequest::new(vec![2], 2)).unwrap();
    c.store(StorePrefixCacheRequest::new(vec![3], 3)).unwrap();
    assert_eq!(c.len(), 2);
    assert!(
        c.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[1]))
            .unwrap()
            .entry().lock().unwrap().take()
            .is_none()
    );
}

#[test]
fn test_capacity_e2e() {
    let c = StdPrefixCache::<u32>::from(4);
    assert_eq!(c.capacity(), 4);
}

#[test]
fn test_len_e2e() {
    let c = StdPrefixCache::from(2);
    assert_eq!(c.len(), 0);
    c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap();
    assert_eq!(c.len(), 1);
}

#[test]
fn test_is_empty_e2e() {
    let c = StdPrefixCache::from(1);
    assert!(c.is_empty());
    c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap();
    assert!(!c.is_empty());
}

#[test]
fn test_clear_e2e() {
    let c = StdPrefixCache::from(2);
    c.store(StorePrefixCacheRequest::new(vec![1], 1)).unwrap();
    c.clear();
    assert!(c.is_empty());
}
