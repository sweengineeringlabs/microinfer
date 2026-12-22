use microinfer_prefix_cache_api::{
    PrefixCache, PrefixCacheBuilder, PrefixCacheError, PrefixCacheSvc, StorePrefixCacheRequest,
    StorePrefixCacheResponse, TakeLongestPrefixPrefixCacheRequest,
    TakeLongestPrefixPrefixCacheResponse,
};

/// Stateless dispatch handler for [`PrefixCacheSvc`].
pub struct PrefixCacheHandler;

impl PrefixCacheHandler {
    /// Take the longest matching cached prefix through any [`PrefixCacheSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "prefix_cache", op = "take_longest_prefix"))]
    pub fn take_longest_prefix<
        V: Send + Sync + 'static,
        S: PrefixCacheSvc,
        C: PrefixCache<V> + Clone + 'static,
    >(
        cache: &C,
        req: TakeLongestPrefixPrefixCacheRequest<'_>,
    ) -> Result<TakeLongestPrefixPrefixCacheResponse<V>, PrefixCacheError> {
        let built = <S as PrefixCacheSvc>::builder(cache.clone()).build();
        let outcome = built.take_longest_prefix(req);
        match &outcome {
            Ok(_) => tracing::debug!(domain = "prefix_cache", op = "take_longest_prefix", status = "ok"),
            Err(err) => tracing::error!(domain = "prefix_cache", op = "take_longest_prefix", error = %err, status = "err"),
        }
        outcome
    }

    /// Store a prefix entry through any [`PrefixCacheSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "prefix_cache", op = "store"))]
    pub fn store<
        V: Send + Sync + 'static,
        S: PrefixCacheSvc,
        C: PrefixCache<V> + Clone + 'static,
    >(
        cache: &C,
        req: StorePrefixCacheRequest<V>,
    ) -> Result<StorePrefixCacheResponse, PrefixCacheError> {
        let built = <S as PrefixCacheSvc>::builder(cache.clone()).build();
        let outcome = built.store(req);
        match &outcome {
            Ok(resp) => tracing::debug!(
                domain = "prefix_cache",
                op = "store",
                stored = resp.stored(),
                status = "ok"
            ),
            Err(err) => tracing::error!(domain = "prefix_cache", op = "store", error = %err, status = "err"),
        }
        outcome
    }
}
