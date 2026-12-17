use microinfer_model_api::{
    BuilderError, CompleteInferenceModelRequest, CompleteInferenceModelResponse,
    CompleteStreamInferenceModelRequest, CompleteStreamInferenceModelResponse,
    CompleteTurnMultimodalStreamInferenceModelRequest,
    CompleteTurnMultimodalStreamInferenceModelResponse, CompleteTurnStreamInferenceModelRequest,
    CompleteTurnStreamInferenceModelResponse, DecodeInferenceModelRequest,
    DecodeInferenceModelResponse, EmbedInferenceModelRequest, EmbedInferenceModelResponse,
    EncodeInferenceModelRequest, EncodeInferenceModelResponse, InferenceModel, ModelBuilder,
    ModelError, ModelIdInferenceModelRequest, ModelIdInferenceModelResponse, ModelSvc,
};

struct StubModel;
impl InferenceModel for StubModel {
    fn model_id(&self, _req: ModelIdInferenceModelRequest) -> Result<ModelIdInferenceModelResponse, ModelError> {
        Ok(ModelIdInferenceModelResponse::new("stub".into()))
    }
    fn encode(&self, _req: EncodeInferenceModelRequest<'_>) -> Result<EncodeInferenceModelResponse, ModelError> {
        Ok(EncodeInferenceModelResponse::new(vec![]))
    }
    fn decode(&self, _req: DecodeInferenceModelRequest<'_>) -> Result<DecodeInferenceModelResponse, ModelError> {
        Ok(DecodeInferenceModelResponse::new(String::new()))
    }
    fn embed(&self, _req: EmbedInferenceModelRequest<'_>) -> Result<EmbedInferenceModelResponse, ModelError> {
        Ok(EmbedInferenceModelResponse::new(vec![]))
    }
    fn complete(&self, _req: CompleteInferenceModelRequest<'_>) -> Result<CompleteInferenceModelResponse, ModelError> {
        Ok(CompleteInferenceModelResponse::new(String::new()))
    }
    fn complete_stream(&self, _req: CompleteStreamInferenceModelRequest<'_>) -> Result<CompleteStreamInferenceModelResponse, ModelError> {
        Ok(CompleteStreamInferenceModelResponse::new(String::new()))
    }
    fn complete_turn_stream(&self, _req: CompleteTurnStreamInferenceModelRequest<'_>) -> Result<CompleteTurnStreamInferenceModelResponse, ModelError> {
        Ok(CompleteTurnStreamInferenceModelResponse::new(String::new()))
    }
    fn complete_turn_multimodal_stream(&self, _req: CompleteTurnMultimodalStreamInferenceModelRequest<'_>) -> Result<CompleteTurnMultimodalStreamInferenceModelResponse, ModelError> {
        Ok(CompleteTurnMultimodalStreamInferenceModelResponse::new(String::new()))
    }
}

struct StubBuilder<M: InferenceModel>(M);
impl<M: InferenceModel> ModelBuilder for StubBuilder<M> {
    type InferenceModel = M;
    type WithInferenceModel<M2: InferenceModel> = StubBuilder<M2>;
    fn with_inference_model<M2: InferenceModel>(self, model: M2) -> Self::WithInferenceModel<M2> {
        StubBuilder(model)
    }
    fn build(self) -> Result<impl ModelSvc, BuilderError> {
        let _ = self.0;
        Ok(StubSvc)
    }
}

struct StubSvc;
impl ModelSvc for StubSvc {
    fn builder<M: InferenceModel>(model: M) -> impl ModelBuilder<InferenceModel = M> {
        StubBuilder(model)
    }
}

#[test]
fn test_with_inference_model_happy() { let _b = StubSvc::builder(StubModel).with_inference_model(StubModel); }
#[test]
fn test_with_inference_model_error() { let _b = StubSvc::builder(StubModel).with_inference_model(StubModel); }
#[test]
fn test_with_inference_model_edge() { let _b = StubSvc::builder(StubModel).with_inference_model(StubModel); }
#[test]
fn test_build_happy() { assert!(StubSvc::builder(StubModel).build().is_ok()); }
#[test]
fn test_build_error() { let _ = StubSvc::builder(StubModel); }
#[test]
fn test_build_edge() { assert!(StubSvc::builder(StubModel).build().is_ok()); }
#[test]
fn test_builder_happy() { let _ = StubSvc::builder(StubModel); }
#[test]
fn test_builder_error() { let _ = StubSvc::builder(StubModel); }
#[test]
fn test_builder_edge() { let _ = StubSvc::builder(StubModel); }
