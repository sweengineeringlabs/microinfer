use microinfer_prefix_cache_api::{PrefixCacheBuilder, PrefixCacheSvc};
use microinfer_prefix_cache_std::{StdPrefixCache, StdPrefixCacheSvc};

#[test]
fn test_with_prefix_cache_e2e() {
    let c1 = StdPrefixCache::<u32>::from(1);
    let c2 = StdPrefixCache::<u32>::from(2);
    assert!(StdPrefixCacheSvc::builder(c1).with_prefix_cache(c2).build().is_ok());
}

#[test]
fn test_build_e2e() {
    let c = StdPrefixCache::<u32>::from(2);
    assert!(StdPrefixCacheSvc::builder(c).build().is_ok());
}
