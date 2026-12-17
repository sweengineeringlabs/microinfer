use microinfer_prefix_cache_api::{PrefixCacheBuilder, PrefixCacheSvc};
use microinfer_prefix_cache_spi::{SpiPrefixCache, SpiPrefixCacheSvc};

#[test]
fn test_builder_int() {
    let c1 = SpiPrefixCache::<u32>::from(1);
    let c2 = SpiPrefixCache::<u32>::from(4);
    assert!(SpiPrefixCacheSvc::builder(c1).with_prefix_cache(c2).build().is_ok());
}
