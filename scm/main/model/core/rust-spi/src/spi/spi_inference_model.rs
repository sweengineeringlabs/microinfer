use llmodel_model_api::{
    DecodeModelEngineRequest, EmbedModelEngineRequest, EmbedPooling, EncodeModelEngineRequest,
    ModelEngine, OptProfile,
};
use microinfer_generation_api::{CompletionParams, ToolCallConstraint};
use microinfer_generation_lib::{Generator, PrefixCacheEntry};
use microinfer_model_api::{
    CompleteInferenceModelRequest, CompleteInferenceModelResponse,
    CompleteStreamInferenceModelRequest, CompleteStreamInferenceModelResponse,
    CompleteTurnMultimodalStreamInferenceModelRequest,
    CompleteTurnMultimodalStreamInferenceModelResponse, CompleteTurnStreamInferenceModelRequest,
    CompleteTurnStreamInferenceModelResponse, DecodeInferenceModelRequest,
    DecodeInferenceModelResponse, EmbedInferenceModelRequest, EmbedInferenceModelResponse,
    EncodeInferenceModelRequest, EncodeInferenceModelResponse, InferenceModel,
    ModelCompletionConfig, ModelError, ModelIdInferenceModelRequest,
    ModelIdInferenceModelResponse, PoolingMode,
};
use microinfer_prefix_cache_api::PrefixCache;

type LoadedParts<E> = (
    E,
    String,
    usize,
    usize,
    Option<String>,
    Option<u32>,
    Option<u32>,
    OptProfile,
);

/// Native Rust inference model implementation of [`InferenceModel`] backed by [`ModelEngine`].
pub struct SpiInferenceModel<E: ModelEngine + Sync, C: PrefixCache<PrefixCacheEntry> + Clone> {
    engine: E,
    model_id: String,
    vocab_size: usize,
    max_seq_len: usize,
    chat_template: Option<String>,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    profile: OptProfile,
    prefix_cache: C,
}

impl<E: ModelEngine + Sync, C: PrefixCache<PrefixCacheEntry> + Clone> From<(LoadedParts<E>, C)>
    for SpiInferenceModel<E, C>
{
    fn from(
        (
            (engine, model_id, vocab_size, max_seq_len, chat_template, eos_token_id, bos_token_id, profile),
            cache,
        ): (LoadedParts<E>, C),
    ) -> Self {
        Self {
            engine,
            model_id,
            vocab_size,
            max_seq_len,
            chat_template,
            eos_token_id,
            bos_token_id,
            profile,
            prefix_cache: cache,
        }
    }
}

impl<E: ModelEngine + Sync, C: PrefixCache<PrefixCacheEntry> + Clone> SpiInferenceModel<E, C> {
    fn generator(&self) -> Generator<'_, E, C> {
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
            Some(self.prefix_cache.clone()),
        )
    }

    fn to_params(cfg: &ModelCompletionConfig) -> CompletionParams {
        let constraint = if cfg.tool_xml() {
            ToolCallConstraint::try_new(true, cfg.tool_required()).ok()
        } else {
            None
        };
        CompletionParams::from_parts(
            cfg.temperature(),
            cfg.max_tokens(),
            Some(cfg.top_k()),
            Some(cfg.top_p()),
            Some(cfg.repetition_penalty()),
            cfg.deadline(),
            cfg.spec_ngram(),
            constraint,
        )
    }
}

impl<E: ModelEngine + Sync + 'static, C: PrefixCache<PrefixCacheEntry> + Clone + 'static>
    InferenceModel for SpiInferenceModel<E, C>
{
    fn model_id(
        &self,
        _req: ModelIdInferenceModelRequest,
    ) -> Result<ModelIdInferenceModelResponse, ModelError> {
        Ok(ModelIdInferenceModelResponse::new(self.model_id.clone()))
    }

    fn encode(
        &self,
        req: EncodeInferenceModelRequest<'_>,
    ) -> Result<EncodeInferenceModelResponse, ModelError> {
        let tokens = self
            .engine
            .encode(EncodeModelEngineRequest::new(req.text()))
            .map_err(|e| ModelError::Tokenizer(e.to_string()))?
            .token_ids()
            .to_vec();
        Ok(EncodeInferenceModelResponse::new(tokens))
    }

    fn decode(
        &self,
        req: DecodeInferenceModelRequest<'_>,
    ) -> Result<DecodeInferenceModelResponse, ModelError> {
        let text = self
            .engine
            .decode(DecodeModelEngineRequest::new(req.tokens()))
            .map_err(|e| ModelError::Tokenizer(e.to_string()))?
            .text()
            .to_owned();
        Ok(DecodeInferenceModelResponse::new(text))
    }

    fn embed(
        &self,
        req: EmbedInferenceModelRequest<'_>,
    ) -> Result<EmbedInferenceModelResponse, ModelError> {
        let pooling = match req.pooling() {
            PoolingMode::Mean => EmbedPooling::Mean,
            PoolingMode::Cls => EmbedPooling::Cls,
        };
        let out_vec = self
            .engine
            .embed(EmbedModelEngineRequest::new(req.token_ids(), pooling, false))
            .map_err(|e| ModelError::Execution(e.to_string()))?
            .embedding()
            .to_vec();
        Ok(EmbedInferenceModelResponse::new(out_vec))
    }

    fn complete(
        &self,
        req: CompleteInferenceModelRequest<'_>,
    ) -> Result<CompleteInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let g = self.generator().configured(&params);
        let text = g
            .generate(req.prompt(), params.max_tokens())
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteInferenceModelResponse::new(text))
    }

    fn complete_stream(
        &self,
        req: CompleteStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let g = self.generator().configured(&params);
        let tx = req.token_tx();
        let text = g
            .generate_stream(req.prompt(), params.max_tokens(), |tok| tx.send(tok).is_ok())
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteStreamInferenceModelResponse::new(text))
    }

    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let g = self.generator().configured(&params);
        let tx = req.token_tx();
        let text = g
            .generate_turn_stream(req.messages(), params.max_tokens(), |tok| {
                tx.send(tok).is_ok()
            })
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteTurnStreamInferenceModelResponse::new(text))
    }

    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let g = self.generator().configured(&params);
        let tx = req.token_tx();
        let imgs: Vec<Vec<u8>> = req.images().iter().map(|s| s.to_vec()).collect();
        let text = g
            .generate_turn_multimodal_stream(
                req.messages(),
                &imgs,
                params.max_tokens(),
                |tok| tx.send(tok).is_ok(),
            )
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteTurnMultimodalStreamInferenceModelResponse::new(text))
    }
}
