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

struct E2eStubModel;
impl InferenceModel for E2eStubModel {
    fn model_id(&self, _req: ModelIdInferenceModelRequest) -> Result<ModelIdInferenceModelResponse, ModelError> {
        Ok(ModelIdInferenceModelResponse::new("e2e".into()))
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
fn test_with_inference_model_e2e_happy() { let _b = SpiModelSvc::builder(E2eStubModel).with_inference_model(E2eStubModel); }
#[test]
fn test_with_inference_model_e2e_error() { let _b = SpiModelSvc::builder(E2eStubModel).with_inference_model(E2eStubModel); }
#[test]
fn test_with_inference_model_e2e_edge() { let _b = SpiModelSvc::builder(E2eStubModel).with_inference_model(E2eStubModel); }
#[test]
fn test_build_e2e_happy() { assert!(SpiModelSvc::builder(E2eStubModel).build().is_ok()); }
#[test]
fn test_build_e2e_error() { let _ = SpiModelSvc::builder(E2eStubModel); }
#[test]
fn test_build_e2e_edge() { assert!(SpiModelSvc::builder(E2eStubModel).build().is_ok()); }
#[test]
fn test_builder_e2e_happy() { let _ = SpiModelSvc::builder(E2eStubModel); }
#[test]
fn test_builder_e2e_error() { let _ = SpiModelSvc::builder(E2eStubModel); }
#[test]
fn test_builder_e2e_edge() { let _ = SpiModelSvc::builder(E2eStubModel); }
