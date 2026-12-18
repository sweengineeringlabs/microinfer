use llmtensor_tensor_api::tensor_ops::TensorOps;
use llmmodel_spi::model::{LanguageModel, OptProfile};
use llmmodel_spi::tokenizer::Tokenizer;
use microinfer_generation_api::{BuilderError, GeneratorBuilder, GeneratorSvc, TextCompleter};
use microinfer_generation_spi::{PrefixCacheSlot, SpiGeneratorSvc, SpiTextCompleter};
use microinfer_prefix_cache_handler::PrefixCacheHandler;

/// Entry point for assembling a [`GeneratorSvc`] or opening a [`TextCompleter`].
pub struct GeneratorHandler;

impl GeneratorHandler {
    /// Open a [`TextCompleter`] bound to a loaded [`LanguageModel`] and [`Tokenizer`].
    pub fn open_text_completer<'a, Ten, M, T>(
        model: &'a M,
        tokenizer: &'a T,
        seed: Ten,
        profile: OptProfile,
        eos_token_id: Option<u32>,
        bos_token_id: Option<u32>,
        chat_template: Option<String>,
    ) -> impl TextCompleter + 'a
    where
        Ten: TensorOps + 'a,
        M: LanguageModel<Ten> + Sync,
        T: Tokenizer + Sync,
    {
        SpiTextCompleter::from((
            model,
            tokenizer,
            seed,
            profile,
            eos_token_id,
            bos_token_id,
            chat_template,
        ))
    }

    /// Open a bounded in-memory [`PrefixCacheSlot`] with the given slot capacity.
    pub fn open_prefix_cache<Ten: TensorOps + 'static>(capacity: usize) -> PrefixCacheSlot<Ten> {
        let cache = PrefixCacheHandler::open_in_memory(capacity);
        PrefixCacheSlot::from_cache(cache)
    }

    /// Assemble a [`GeneratorSvc`] from a [`TextCompleter`].
    pub fn build_service<C: TextCompleter>(
        completer: C,
    ) -> Result<impl GeneratorSvc, BuilderError> {
        SpiGeneratorSvc::builder(completer).build()
    }
}
