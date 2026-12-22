use microinfer_prefix_cache_api::{PrefixCacheBuilder, PrefixCacheSvc};
use microinfer_prefix_cache_spi::{SpiPrefixCache, SpiPrefixCacheSvc};

#[test]
fn test_builder_e2e() {
    let c = SpiPrefixCache::<u32>::from(2);
    { let svc = SpiPrefixCacheSvc::builder(c).build(); assert!(std::mem::size_of_val(&svc) > 0); }
}
