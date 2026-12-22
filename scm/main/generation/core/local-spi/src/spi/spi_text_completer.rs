use std::sync::{Arc, Mutex};

use llmodel_model_api::{ModelEngine, OptProfile};
use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, GenerationError, GenerationResult, PrefixCacheEntry,
    TextCompleter,
};
use microinfer_prefix_cache_api::PrefixCache;

use crate::vo::Generator;

pub(crate) struct CompleterState<M: ModelEngine + Sync, C: PrefixCache<PrefixCacheEntry> + Clone> {
    engine: Arc<M>,
    vocab_size: usize,
    max_seq_len: usize,
    profile: OptProfile,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    chat_template: Option<String>,
    prefix_cache: Option<C>,
}

impl<M: ModelEngine + Sync, C: PrefixCache<PrefixCacheEntry> + Clone> CompleterState<M, C> {
    fn generator(&self) -> Generator<'_, M, C> {
        let _ = self.profile;
        Generator::from_config(
            &self.engine,
            self.vocab_size,
            self.max_seq_len,
            0.0,
            self.eos_token_id,
            self.bos_token_id,
            self.chat_template.clone(),
            Some(self.max_seq_len),
            self.prefix_cache.clone(),
        )
    }
}

/// SPI [`TextCompleter`] backed by [`Generator`].
pub struct SpiTextCompleter<M: ModelEngine + Sync, C: PrefixCache<PrefixCacheEntry> + Clone>(
    Mutex<CompleterState<M, C>>,
);

impl<M: ModelEngine + Sync, C: PrefixCache<PrefixCacheEntry> + Clone>
    From<(
        Arc<M>,
        usize,
        usize,
        OptProfile,
        Option<u32>,
        Option<u32>,
        Option<String>,
        Option<C>,
    )> for SpiTextCompleter<M, C>
{
    fn from(
        (
            engine,
            vocab_size,
            max_seq_len,
            profile,
            eos_token_id,
            bos_token_id,
            chat_template,
            prefix_cache,
        ): (
            Arc<M>,
            usize,
            usize,
            OptProfile,
            Option<u32>,
            Option<u32>,
            Option<String>,
            Option<C>,
        ),
    ) -> Self {
        Self(Mutex::new(CompleterState {
            engine,
            vocab_size,
            max_seq_len,
            profile,
            eos_token_id,
            bos_token_id,
            chat_template,
            prefix_cache,
        }))
    }
}

impl<M: ModelEngine + Sync, C: PrefixCache<PrefixCacheEntry> + Clone> TextCompleter
    for SpiTextCompleter<M, C>
{
    fn complete(
        &self,
        req: CompleteTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteTextCompleterResponse> {
        let state = self.0.lock().map_err(|_| {
            GenerationError::Generation("SpiTextCompleter mutex poisoned".into())
        })?;
        let g = state.generator().configured(req.params());
        Ok(CompleteTextCompleterResponse::new(
            g.generate(req.prompt(), req.params().max_tokens())?,
        ))
    }

    fn complete_stream(
        &self,
        req: CompleteStreamTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteStreamTextCompleterResponse> {
        let state = self.0.lock().map_err(|_| {
            GenerationError::Generation("SpiTextCompleter mutex poisoned".into())
        })?;
        let g = state.generator().configured(req.params());
        let tx = req.token_tx();
        Ok(CompleteStreamTextCompleterResponse::new(g.generate_stream(
            req.prompt(),
            req.params().max_tokens(),
            |tok| tx.send(tok).is_ok(),
        )?))
    }

    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteTurnStreamTextCompleterResponse> {
        let state = self.0.lock().map_err(|_| {
            GenerationError::Generation("SpiTextCompleter mutex poisoned".into())
        })?;
        let g = state.generator().configured(req.params());
        let tx = req.token_tx();
        Ok(CompleteTurnStreamTextCompleterResponse::new(
            g.generate_turn_stream(req.messages(), req.params().max_tokens(), |tok| {
                tx.send(tok).is_ok()
            })?,
        ))
    }

    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteTurnMultimodalStreamTextCompleterResponse> {
        let state = self.0.lock().map_err(|_| {
            GenerationError::Generation("SpiTextCompleter mutex poisoned".into())
        })?;
        let g = state.generator().configured(req.params());
        let tx = req.token_tx();
        Ok(CompleteTurnMultimodalStreamTextCompleterResponse::new(
            g.generate_turn_multimodal_stream(
                req.messages(),
                req.images(),
                req.params().max_tokens(),
                |tok| tx.send(tok).is_ok(),
            )?,
        ))
    }
}
