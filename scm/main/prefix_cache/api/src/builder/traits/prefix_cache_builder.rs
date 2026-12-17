use crate::builder::error::BuilderError;
use crate::traits::{PrefixCache, PrefixCacheSvc};

/// Builder contract for [`PrefixCacheSvc`].
///
/// ```compile_fail
/// use microinfer_prefix_cache_api::PrefixCacheBuilder;
/// fn bad<B: PrefixCacheBuilder<u32>>(b: B) {
///     let _ = b.with_prefix_cache(42u32);
/// }
/// ```
pub trait PrefixCacheBuilder<V: Send + Sync + 'static>: Sized {
    /// Installed [`PrefixCache`] slot type.
    type PrefixCache: PrefixCache<V>;
    /// Type-changing builder state after attaching a [`PrefixCache`].
    type WithPrefixCache<C: PrefixCache<V>>: PrefixCacheBuilder<V, PrefixCache = C>;

    /// Attach a [`PrefixCache`] capability.
    fn with_prefix_cache<C: PrefixCache<V>>(self, cache: C) -> Self::WithPrefixCache<C>;

    /// Build and validate the assembled [`PrefixCacheSvc`].
    fn build(self) -> Result<impl PrefixCacheSvc, BuilderError>;
}
