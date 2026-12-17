use microinfer_prefix_cache_api::{PrefixCacheBuilder, PrefixCacheSvc};
use microinfer_prefix_cache_spi::{SpiPrefixCache, SpiPrefixCacheSvc};

#[test]
fn test_builder_e2e() {
    let c = SpiPrefixCache::<u32>::from(2);
    assert!(SpiPrefixCacheSvc::builder(c).build().is_ok());
}
