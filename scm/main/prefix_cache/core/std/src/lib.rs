//! # microinfer-prefix-cache-std
//!
//! Standard in-memory LRU [`PrefixCache`](microinfer_prefix_cache_api::PrefixCache) implementation.
//!
//! ```compile_fail,E0603
//! use microinfer_prefix_cache_std::std::StdPrefixCache;
//! ```
//!
//! ```compile_fail,E0603
//! use microinfer_prefix_cache_std::std::svc::StdPrefixCacheSvc;
//! ```

mod std;

pub use std::{StdPrefixCache, StdPrefixCacheSvc};
