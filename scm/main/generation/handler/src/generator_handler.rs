use llmtensor_tensor_api::tensor_ops::TensorOps;
use microinfer_generation_spi::PrefixCacheSlot;
use microinfer_prefix_cache_handler::PrefixCacheHandler;

/// Entry point for opening a [`PrefixCacheSlot`].
pub struct GeneratorHandler;

impl GeneratorHandler {
    /// Open a bounded in-memory [`PrefixCacheSlot`] with the given slot capacity.
    pub fn open_prefix_cache<Ten: TensorOps + 'static>(capacity: usize) -> PrefixCacheSlot<Ten> {
        let cache = PrefixCacheHandler::open_in_memory(capacity);
        PrefixCacheSlot::from_cache(cache)
    }
}
