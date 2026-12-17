use microinfer_prefix_cache_api::{
    PrefixCache, StorePrefixCacheRequest, TakeLongestPrefixPrefixCacheRequest,
};
use microinfer_prefix_cache_std::StdPrefixCache;

#[test]
fn test_lru_eviction_and_prefix_hit_int() {
    let c = StdPrefixCache::from(2);
    c.store(StorePrefixCacheRequest::new(vec![10, 20], "a".to_string())).unwrap();
    c.store(StorePrefixCacheRequest::new(vec![30, 40], "b".to_string())).unwrap();
    c.store(StorePrefixCacheRequest::new(vec![50, 60], "c".to_string())).unwrap();
    assert_eq!(c.len(), 2);
    assert!(
        c.take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[10, 20]))
            .unwrap()
            .entry().lock().unwrap().take()
            .is_none()
    );
    let hit = c
        .take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&[30, 40, 99]))
        .unwrap();
    assert_eq!(hit.entry().lock().unwrap().take(), Some((vec![30, 40], "b".to_string())));
}
