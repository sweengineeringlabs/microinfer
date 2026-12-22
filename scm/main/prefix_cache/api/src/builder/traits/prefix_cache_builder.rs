use crate::traits::PrefixCache;

/// Builder contract for [`PrefixCache`].
pub trait PrefixCacheBuilder<V: Send + Sync + 'static>: Sized {
    /// Build the assembled [`PrefixCache`].
    fn build(self) -> impl PrefixCache<V>;
}
