use std::sync::Arc;

use llmodel_model_api::{
    DecodeModelEngineRequest, EncodeModelEngineRequest, ForwardHiddenStatesModelEngineRequest,
    ModelEngine,
};
use swe_ml_embedding::{EmbeddingPooling, L2Normalize, Normalize, pool_hidden_states};
use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterRequest, CompleteTurnStreamTextCompleterRequest,
    CompletionParams, TextCompleter, ToolCallConstraint,
};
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

/// Native Rust inference model implementation of [`InferenceModel`] backed by
/// a [`ModelEngine`] and a [`TextCompleter`].
pub struct SpiInferenceModel<E: ModelEngine + Sync, T: TextCompleter> {
    engine: Arc<E>,
    model_id: String,
    completer: T,
}

impl<E: ModelEngine + Sync, T: TextCompleter> From<(Arc<E>, String, T)>
    for SpiInferenceModel<E, T>
{
    fn from((engine, model_id, completer): (Arc<E>, String, T)) -> Self {
        Self {
            engine,
            model_id,
            completer,
        }
    }
}

impl<E: ModelEngine + Sync, T: TextCompleter> SpiInferenceModel<E, T> {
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

impl<E: ModelEngine + Sync + 'static, T: TextCompleter + 'static> InferenceModel
    for SpiInferenceModel<E, T>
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
            PoolingMode::Mean => EmbeddingPooling::Mean,
            PoolingMode::Cls => EmbeddingPooling::Cls,
        };
        let resp = self
            .engine
            .forward_hidden_states(ForwardHiddenStatesModelEngineRequest::new(req.token_ids()))
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        let mut out_vec = pool_hidden_states(
            resp.hidden_states(),
            resp.seq_len(),
            resp.hidden_dim(),
            pooling,
        )
        .map_err(|e| ModelError::Execution(e.to_string()))?;
        L2Normalize
            .normalize(&mut out_vec)
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(EmbedInferenceModelResponse::new(out_vec))
    }

    fn complete(
        &self,
        req: CompleteInferenceModelRequest<'_>,
    ) -> Result<CompleteInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let resp = self
            .completer
            .complete(CompleteTextCompleterRequest::new(req.prompt(), &params))
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteInferenceModelResponse::new(resp.text().to_owned()))
    }

    fn complete_stream(
        &self,
        req: CompleteStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let resp = self
            .completer
            .complete_stream(CompleteStreamTextCompleterRequest::new(
                req.prompt(),
                &params,
                req.token_tx().clone(),
            ))
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteStreamInferenceModelResponse::new(
            resp.text().to_owned(),
        ))
    }

    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let resp = self
            .completer
            .complete_turn_stream(CompleteTurnStreamTextCompleterRequest::new(
                req.messages(),
                &params,
                req.token_tx().clone(),
            ))
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteTurnStreamInferenceModelResponse::new(
            resp.text().to_owned(),
        ))
    }

    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamInferenceModelResponse, ModelError> {
        let params = Self::to_params(req.config());
        let imgs: Vec<Vec<u8>> = req.images().iter().map(|s| s.to_vec()).collect();
        let resp = self
            .completer
            .complete_turn_multimodal_stream(CompleteTurnMultimodalStreamTextCompleterRequest::new(
                req.messages(),
                &imgs,
                &params,
                req.token_tx().clone(),
            ))
            .map_err(|e| ModelError::Execution(e.to_string()))?;
        Ok(CompleteTurnMultimodalStreamInferenceModelResponse::new(
            resp.text().to_owned(),
        ))
    }
}
