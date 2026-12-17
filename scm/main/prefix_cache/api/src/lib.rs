//! # microinfer-prefix-cache-api
//!
//! Pure domain contract for `prefix_cache`: defines [`PrefixCache`], [`PrefixCacheSvc`],
//! [`PrefixCacheBuilder`], [`PrefixCacheError`], and [`BuilderError`].

mod builder;
mod dto;
mod error;
mod traits;

pub use builder::{BuilderError, PrefixCacheBuilder};
pub use dto::{
    StorePrefixCacheRequest, StorePrefixCacheResponse, TakeLongestPrefixPrefixCacheRequest,
    TakeLongestPrefixPrefixCacheResponse,
};
pub use error::PrefixCacheError;
pub use traits::{PrefixCache, PrefixCacheSvc};

/// ```compile_fail
/// use microinfer_prefix_cache_api::builder::PrefixCacheBuilder;
/// ```
#[doc(hidden)]
pub fn _prove_builder_is_private() {}

/// ```compile_fail
/// use microinfer_prefix_cache_api::dto::StorePrefixCacheRequest;
/// ```
#[doc(hidden)]
pub fn _prove_dto_is_private() {}

/// ```compile_fail
/// use microinfer_prefix_cache_api::error::PrefixCacheError;
/// ```
#[doc(hidden)]
pub fn _prove_error_is_private() {}

/// ```compile_fail
/// use microinfer_prefix_cache_api::traits::PrefixCache;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}
