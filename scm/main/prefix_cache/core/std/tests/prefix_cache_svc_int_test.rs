use microinfer_prefix_cache_api::{PrefixCache, PrefixCacheBuilder, PrefixCacheSvc};
use microinfer_prefix_cache_std::{StdPrefixCache, StdPrefixCacheSvc};

#[test]
fn test_svc_int() {
    let c = StdPrefixCache::<u32>::from(1);
    assert_eq!(c.capacity(), 1);
    assert!(StdPrefixCacheSvc::builder(c).build().is_ok());
}
