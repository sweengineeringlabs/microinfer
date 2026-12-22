use crate::builder::PrefixCacheBuilder;
use crate::traits::PrefixCache;

/// Root service facade for `prefix_cache`.
pub trait PrefixCacheSvc: Send + Sync {
    /// Construct a builder starting from a [`PrefixCache`] implementation.
    fn builder<V: Send + Sync + 'static, C: PrefixCache<V> + 'static>(
        cache: C,
    ) -> impl PrefixCacheBuilder<V>;
}
