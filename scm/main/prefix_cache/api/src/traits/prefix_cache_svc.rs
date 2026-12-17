use crate::builder::PrefixCacheBuilder;
use crate::traits::PrefixCache;

/// Root service facade for `prefix_cache`.
pub trait PrefixCacheSvc {
    /// Construct a builder starting from a [`PrefixCache`] implementation.
    fn builder<V: Send + Sync + 'static, C: PrefixCache<V>>(
        cache: C,
    ) -> impl PrefixCacheBuilder<V, PrefixCache = C>;
}
