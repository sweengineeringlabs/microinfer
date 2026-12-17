use microinfer_prefix_cache_api::{PrefixCacheBuilder, PrefixCacheSvc};
use microinfer_prefix_cache_std::{StdPrefixCache, StdPrefixCacheSvc};

#[test]
fn test_builder_e2e() {
    let c = StdPrefixCache::<u32>::from(2);
    assert!(StdPrefixCacheSvc::builder(c).build().is_ok());
}
