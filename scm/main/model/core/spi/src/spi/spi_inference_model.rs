use llmmodel_layers::PoolingStrategy;
use llmmodel_loader::LoadedModel;
use llmmodel_model::{LlmModel, OptProfile};
use llmmodel_tokenizer::{Tokenizer, TokenizerResult};
use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterRequest, CompleteTurnStreamTextCompleterRequest,
    CompletionParams, TextCompleter, ToolCallConstraint,
};
use microinfer_generation_spi::{PrefixCacheSlot, SpiTextCompleter};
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
use swe_ml_tensor::{DType, Tensor, f32_vec_to_bytes};

/// Native Rust inference model implementation of [`InferenceModel`].
pub struct SpiInferenceModel {
    model: LlmModel,
    tokenizer: Box<dyn Tokenizer + Send + Sync>,
    model_id: String,
    chat_template: Option<String>,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    profile: OptProfile,
    prefix_cache: Option<PrefixCacheSlot>,
}

impl From<LoadedModel> for SpiInferenceModel {
    fn from(l: LoadedModel) -> Self {
        let (model, tokenizer, model_id, chat_template, eos_token_id, bos_token_id, profile) =
            l.into_parts();
        Self {
            model,
            tokenizer,
            model_id,
            chat_template,
            eos_token_id,
            bos_token_id,
            profile,
            prefix_cache: None,
        }
    }
}

impl From<(LoadedModel, PrefixCacheSlot)> for SpiInferenceModel {
    fn from((l, cache): (LoadedModel, PrefixCacheSlot)) -> Self {
        let mut m = Self::from(l);
        m.prefix_cache = Some(cache);
        m
    }
}

impl SpiInferenceModel {
    fn completer(&self) -> SpiTextCompleter<'_> {
        SpiTextCompleter::from((
            &self.model,
            self,
            self.profile,
            self.eos_token_id,
            self.bos_token_id,
            self.chat_template.clone(),
            self.prefix_cache.clone(),
        ))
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

impl Tokenizer for SpiInferenceModel {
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

impl InferenceModel for SpiInferenceModel {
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
        let res = self
            .completer()
            .complete(CompleteTextCompleterRequest::new(req.prompt(), &params))
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteInferenceModelResponse::new(res.text().to_owned()))
    }

    fn complete_stream(
        &self,
        req: CompleteStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let res = self
            .completer()
            .complete_stream(CompleteStreamTextCompleterRequest::new(
                req.prompt(),
                &params,
                req.token_tx().clone(),
            ))
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteStreamInferenceModelResponse::new(
            res.text().to_owned(),
        ))
    }

    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let res = self
            .completer()
            .complete_turn_stream(CompleteTurnStreamTextCompleterRequest::new(
                req.messages(),
                &params,
                req.token_tx().clone(),
            ))
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteTurnStreamInferenceModelResponse::new(
            res.text().to_owned(),
        ))
    }

    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let imgs: Vec<Vec<u8>> = req.images().iter().map(|s| s.to_vec()).collect();
        let res = self
            .completer()
            .complete_turn_multimodal_stream(
                CompleteTurnMultimodalStreamTextCompleterRequest::new(
                    req.messages(),
                    &imgs,
                    &params,
                    req.token_tx().clone(),
                ),
            )
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteTurnMultimodalStreamInferenceModelResponse::new(
            res.text().to_owned(),
        ))
    }
}

