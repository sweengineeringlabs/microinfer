use microinfer_prefix_cache_api::{PrefixCache, PrefixCacheBuilder, PrefixCacheSvc};
use microinfer_prefix_cache_spi::{SpiPrefixCache, SpiPrefixCacheSvc};

#[test]
fn test_svc_int() {
    let c = SpiPrefixCache::<u32>::from(1);
    assert_eq!(c.capacity(), 1);
    assert!(SpiPrefixCacheSvc::builder(c).build().is_ok());
}
