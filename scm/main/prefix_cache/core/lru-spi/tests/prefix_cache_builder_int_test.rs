use microinfer_prefix_cache_api::{PrefixCache, PrefixCacheBuilder, PrefixCacheSvc};
use microinfer_prefix_cache_spi::{SpiPrefixCache, SpiPrefixCacheSvc};

#[test]
fn test_build_int() {
    let c: SpiPrefixCache<u32> = SpiPrefixCache::from(2);
    let built = SpiPrefixCacheSvc::builder(c).build();
    assert_eq!(built.capacity(), 2);
}
