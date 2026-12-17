use microinfer_prefix_cache_api::{
    PrefixCache, StorePrefixCacheRequest, TakeLongestPrefixPrefixCacheRequest,
};
use microinfer_prefix_cache_spi::SpiPrefixCache;

#[test]
fn test_take_longest_prefix_int_happy() {
    let c = SpiPrefixCache::from(2);
    c.store(StorePrefixCacheRequest::new(vec![10, 20], "a".to_string())).unwrap();
    let hit = c
        .take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[10, 20, 99]))
        .unwrap();
    assert_eq!(hit.entry().lock().unwrap().take(), Some((vec![10, 20], "a".to_string())));
}

#[test]
fn test_take_longest_prefix_int_error() {
    let c = SpiPrefixCache::<String>::from(2);
    assert!(c.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[])).is_err());
}

#[test]
fn test_take_longest_prefix_int_edge() {
    let c = SpiPrefixCache::<String>::from(2);
    assert!(
        c.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[99]))
            .unwrap()
            .entry()
            .lock()
            .unwrap()
            .take()
            .is_none()
    );
}

#[test]
fn test_store_int_happy() {
    let c = SpiPrefixCache::from(2);
    assert!(c.store(StorePrefixCacheRequest::new(vec![1], "x".to_string())).unwrap().stored());
}

#[test]
fn test_store_int_error() {
    let c = SpiPrefixCache::from(2);
    assert!(c.store(StorePrefixCacheRequest::new(vec![], "x".to_string())).is_err());
}

#[test]
fn test_store_int_edge() {
    let c = SpiPrefixCache::from(2);
    c.store(StorePrefixCacheRequest::new(vec![10, 20], "a".to_string())).unwrap();
    c.store(StorePrefixCacheRequest::new(vec![30, 40], "b".to_string())).unwrap();
    c.store(StorePrefixCacheRequest::new(vec![50, 60], "c".to_string())).unwrap();
    assert_eq!(c.len(), 2);
    assert!(
        c.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[10, 20]))
            .unwrap()
            .entry()
            .lock()
            .unwrap()
            .take()
            .is_none()
    );
}
