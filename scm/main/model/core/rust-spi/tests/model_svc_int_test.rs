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
use microinfer_model_spi::SpiModelSvc;

struct IntStubModel(&'static str);
impl InferenceModel for IntStubModel {
    fn model_id(&self, _req: ModelIdInferenceModelRequest) -> Result<ModelIdInferenceModelResponse, ModelError> {
        if self.0.is_empty() {
            return Err(ModelError::Execution("empty".into()));
        }
        Ok(ModelIdInferenceModelResponse::new(self.0.into()))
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

#[test]
fn test_builder_int_happy() {
    let built = SpiModelSvc::builder(IntStubModel("svc-int")).build();
    assert_eq!(built.model_id(ModelIdInferenceModelRequest::new()).unwrap().id(), "svc-int");
}

#[test]
fn test_builder_int_error() {
    let built = SpiModelSvc::builder(IntStubModel("")).build();
    assert!(built.model_id(ModelIdInferenceModelRequest::new()).is_err());
}

#[test]
fn test_builder_int_edge() {
    let built = SpiModelSvc::builder(IntStubModel("r")).build();
    assert_eq!(built.model_id(ModelIdInferenceModelRequest::new()).unwrap().id().len(), 1);
}
