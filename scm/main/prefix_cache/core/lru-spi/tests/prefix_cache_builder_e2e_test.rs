use microinfer_prefix_cache_api::{PrefixCacheBuilder, PrefixCacheSvc};
use microinfer_prefix_cache_spi::{SpiPrefixCache, SpiPrefixCacheSvc};

#[test]
fn test_with_prefix_cache_e2e() {
    let c1 = SpiPrefixCache::<u32>::from(1);
    let c2 = SpiPrefixCache::<u32>::from(2);
    assert!(SpiPrefixCacheSvc::builder(c1).with_prefix_cache(c2).build().is_ok());
}

#[test]
fn test_build_e2e() {
    let c = SpiPrefixCache::<u32>::from(2);
    assert!(SpiPrefixCacheSvc::builder(c).build().is_ok());
}
