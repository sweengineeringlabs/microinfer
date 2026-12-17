use llmmodel_layers::PoolingStrategy;
use llmmodel_model::{LanguageModel, LlmModel, OptProfile};
use llmmodel_tokenizer::{Tokenizer, TokenizerResult};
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
use swe_ml_tensor::{DType, Tensor, f32_vec_to_bytes};

type LoadedParts = (
    LlmModel,
    Box<dyn Tokenizer + Send + Sync>,
    String,
    Option<String>,
    Option<u32>,
    Option<u32>,
    OptProfile,
);

/// Native Rust inference model implementation of [`InferenceModel`].
pub struct SpiInferenceModel<C: PrefixCache<PrefixCacheEntry> + Clone> {
    model: LlmModel,
    tokenizer: Box<dyn Tokenizer + Send + Sync>,
    model_id: String,
    chat_template: Option<String>,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    profile: OptProfile,
    prefix_cache: C,
}

impl<C: PrefixCache<PrefixCacheEntry> + Clone> From<(LoadedParts, C)> for SpiInferenceModel<C> {
    fn from(((model, tokenizer, model_id, chat_template, eos_token_id, bos_token_id, profile), cache): (LoadedParts, C)) -> Self {
        Self {
            model,
            tokenizer,
            model_id,
            chat_template,
            eos_token_id,
            bos_token_id,
            profile,
            prefix_cache: cache,
        }
    }
}

impl<C: PrefixCache<PrefixCacheEntry> + Clone> SpiInferenceModel<C> {
    fn generator(&self) -> Generator<'_, LlmModel, Self, C> {
        let _ = self.profile;
        Generator::from_config(
            &self.model,
            self,
            0.0,
            self.eos_token_id,
            self.bos_token_id,
            self.chat_template.clone(),
            Some(self.model.max_sequence_length()),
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

impl<C: PrefixCache<PrefixCacheEntry> + Clone> Tokenizer for SpiInferenceModel<C> {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.tokenizer.encode(text)
    }

    fn decode(&self, tokens: &[u32]) -> TokenizerResult<String> {
        self.tokenizer.decode(tokens)
    }

    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }
}

impl<C: PrefixCache<PrefixCacheEntry> + Clone + 'static> InferenceModel for SpiInferenceModel<C> {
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
            .tokenizer
            .encode(req.text())
            .map_err(|e| ModelError::Tokenizer(e.to_string()))?;
        Ok(EncodeInferenceModelResponse::new(tokens))
    }

    fn decode(
        &self,
        req: DecodeInferenceModelRequest<'_>,
    ) -> Result<DecodeInferenceModelResponse, ModelError> {
        let text = self
            .tokenizer
            .decode(req.tokens())
            .map_err(|e| ModelError::Tokenizer(e.to_string()))?;
        Ok(DecodeInferenceModelResponse::new(text))
    }

    fn embed(
        &self,
        req: EmbedInferenceModelRequest<'_>,
    ) -> Result<EmbedInferenceModelResponse, ModelError> {
        let strategy = match req.pooling() {
            PoolingMode::Mean => PoolingStrategy::Mean,
            PoolingMode::Cls => PoolingStrategy::Cls,
        };
        let token_ids = req.token_ids();
        let seq_len = token_ids.len();
        let input_data: Vec<f32> = token_ids.iter().map(|&t| t as f32).collect();
        let input_tensor = Tensor::new(f32_vec_to_bytes(input_data), vec![1, seq_len], DType::F32);
        let out = self
            .model
            .embed(&input_tensor, strategy)
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(EmbedInferenceModelResponse::new(out.iter().collect()))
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

