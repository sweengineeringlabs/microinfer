use microinfer_model_api::{
    CompleteInferenceModelRequest, CompleteInferenceModelResponse,
    CompleteStreamInferenceModelRequest, CompleteStreamInferenceModelResponse,
    CompleteTurnMultimodalStreamInferenceModelRequest,
    CompleteTurnMultimodalStreamInferenceModelResponse, CompleteTurnStreamInferenceModelRequest,
    CompleteTurnStreamInferenceModelResponse, DecodeInferenceModelRequest,
    DecodeInferenceModelResponse, EmbedInferenceModelRequest, EmbedInferenceModelResponse,
    EncodeInferenceModelRequest, EncodeInferenceModelResponse, InferenceModel, ModelBuilder,
    ModelError, ModelIdInferenceModelRequest, ModelIdInferenceModelResponse, ModelSvc,
};

/// Stateless dispatch handler for [`ModelSvc`].
pub struct ModelHandler;

impl ModelHandler {
    /// Return the loaded model identifier through any [`ModelSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "model", op = "model_id"))]
    pub fn model_id<S: ModelSvc, M: InferenceModel + 'static>(
        model: M,
        req: ModelIdInferenceModelRequest,
    ) -> Result<ModelIdInferenceModelResponse, ModelError> {
        let built = <S as ModelSvc>::builder(model).build();
        let outcome = built.model_id(req);
        match &outcome {
            Ok(resp) => tracing::debug!(domain = "model", op = "model_id", id = resp.id(), status = "ok"),
            Err(err) => tracing::error!(domain = "model", op = "model_id", error = %err, status = "err"),
        }
        outcome
    }

    /// Encode text through any [`ModelSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "model", op = "encode"))]
    pub fn encode<S: ModelSvc, M: InferenceModel + 'static>(
        model: M,
        req: EncodeInferenceModelRequest<'_>,
    ) -> Result<EncodeInferenceModelResponse, ModelError> {
        let built = <S as ModelSvc>::builder(model).build();
        let outcome = built.encode(req);
        match &outcome {
            Ok(resp) => tracing::debug!(domain = "model", op = "encode", tokens = resp.tokens().len(), status = "ok"),
            Err(err) => tracing::error!(domain = "model", op = "encode", error = %err, status = "err"),
        }
        outcome
    }

    /// Decode tokens through any [`ModelSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "model", op = "decode"))]
    pub fn decode<S: ModelSvc, M: InferenceModel + 'static>(
        model: M,
        req: DecodeInferenceModelRequest<'_>,
    ) -> Result<DecodeInferenceModelResponse, ModelError> {
        let built = <S as ModelSvc>::builder(model).build();
        let outcome = built.decode(req);
        match &outcome {
            Ok(resp) => tracing::debug!(domain = "model", op = "decode", bytes = resp.text().len(), status = "ok"),
            Err(err) => tracing::error!(domain = "model", op = "decode", error = %err, status = "err"),
        }
        outcome
    }

    /// Compute embeddings through any [`ModelSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "model", op = "embed"))]
    pub fn embed<S: ModelSvc, M: InferenceModel + 'static>(
        model: M,
        req: EmbedInferenceModelRequest<'_>,
    ) -> Result<EmbedInferenceModelResponse, ModelError> {
        let built = <S as ModelSvc>::builder(model).build();
        let outcome = built.embed(req);
        match &outcome {
            Ok(resp) => tracing::debug!(domain = "model", op = "embed", dims = resp.embedding().len(), status = "ok"),
            Err(err) => tracing::error!(domain = "model", op = "embed", error = %err, status = "err"),
        }
        outcome
    }

    /// Run a non-streaming completion through any [`ModelSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "model", op = "complete"))]
    pub fn complete<S: ModelSvc, M: InferenceModel + 'static>(
        model: M,
        req: CompleteInferenceModelRequest<'_>,
    ) -> Result<CompleteInferenceModelResponse, ModelError> {
        let built = <S as ModelSvc>::builder(model).build();
        let outcome = built.complete(req);
        match &outcome {
            Ok(resp) => tracing::debug!(domain = "model", op = "complete", bytes = resp.text().len(), status = "ok"),
            Err(err) => tracing::error!(domain = "model", op = "complete", error = %err, status = "err"),
        }
        outcome
    }

    /// Run a streaming completion through any [`ModelSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "model", op = "complete_stream"))]
    pub fn complete_stream<S: ModelSvc, M: InferenceModel + 'static>(
        model: M,
        req: CompleteStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteStreamInferenceModelResponse, ModelError> {
        let built = <S as ModelSvc>::builder(model).build();
        let outcome = built.complete_stream(req);
        match &outcome {
            Ok(resp) => tracing::debug!(domain = "model", op = "complete_stream", bytes = resp.text().len(), status = "ok"),
            Err(err) => tracing::error!(domain = "model", op = "complete_stream", error = %err, status = "err"),
        }
        outcome
    }

    /// Run a streaming chat turn through any [`ModelSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "model", op = "complete_turn_stream"))]
    pub fn complete_turn_stream<S: ModelSvc, M: InferenceModel + 'static>(
        model: M,
        req: CompleteTurnStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnStreamInferenceModelResponse, ModelError> {
        let built = <S as ModelSvc>::builder(model).build();
        let outcome = built.complete_turn_stream(req);
        match &outcome {
            Ok(resp) => tracing::debug!(domain = "model", op = "complete_turn_stream", bytes = resp.text().len(), status = "ok"),
            Err(err) => tracing::error!(domain = "model", op = "complete_turn_stream", error = %err, status = "err"),
        }
        outcome
    }

    /// Run a multimodal streaming chat turn through any [`ModelSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "model", op = "complete_turn_multimodal_stream"))]
    pub fn complete_turn_multimodal_stream<S: ModelSvc, M: InferenceModel + 'static>(
        model: M,
        req: CompleteTurnMultimodalStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamInferenceModelResponse, ModelError> {
        let built = <S as ModelSvc>::builder(model).build();
        let outcome = built.complete_turn_multimodal_stream(req);
        match &outcome {
            Ok(resp) => tracing::debug!(domain = "model", op = "complete_turn_multimodal_stream", bytes = resp.text().len(), status = "ok"),
            Err(err) => tracing::error!(domain = "model", op = "complete_turn_multimodal_stream", error = %err, status = "err"),
        }
        outcome
    }
}
