//! # microinfer-prefix-cache-spi
//!
//! Standard in-memory LRU [`PrefixCache`](microinfer_prefix_cache_api::PrefixCache) implementation.
//!
//! ```compile_fail,E0603
//! use microinfer_prefix_cache_spi::spi::SpiPrefixCache;
//! ```
//!
//! ```compile_fail,E0603
//! use microinfer_prefix_cache_spi::spi::svc::SpiPrefixCacheSvc;
//! ```

mod spi;

pub use spi::{SpiPrefixCache, SpiPrefixCacheSvc};
