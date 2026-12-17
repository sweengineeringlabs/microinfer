use microinfer_prefix_cache_api::{PrefixCacheBuilder, PrefixCacheSvc};
use microinfer_prefix_cache_std::{StdPrefixCache, StdPrefixCacheSvc};

#[test]
fn test_builder_int() {
    let c1 = StdPrefixCache::<u32>::from(1);
    let c2 = StdPrefixCache::<u32>::from(4);
    assert!(StdPrefixCacheSvc::builder(c1).with_prefix_cache(c2).build().is_ok());
}
