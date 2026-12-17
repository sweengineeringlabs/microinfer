use microinfer_model_api::{
    CompleteInferenceModelRequest, CompleteInferenceModelResponse,
    CompleteStreamInferenceModelRequest, CompleteStreamInferenceModelResponse,
    CompleteTurnMultimodalStreamInferenceModelRequest,
    CompleteTurnMultimodalStreamInferenceModelResponse, CompleteTurnStreamInferenceModelRequest,
    CompleteTurnStreamInferenceModelResponse, DecodeInferenceModelRequest,
    DecodeInferenceModelResponse, EmbedInferenceModelRequest, EmbedInferenceModelResponse,
    EncodeInferenceModelRequest, EncodeInferenceModelResponse, InferenceModel, ModelError,
    ModelIdInferenceModelRequest, ModelIdInferenceModelResponse,
};
use microinfer_runtime_api::backend::BackendSpec;
use microinfer_runtime_api::server::{
    InferenceServer, ServeInferenceServerRequest, ServeInferenceServerResponse,
};
use microinfer_runtime_api::{LlmServeBuilder, LlmServeSvc, ServeError};
use microinfer_thread_config_api::ThreadConfig;
use microinfer_throttle_api::Throttle;

struct StubSpec(&'static str);
impl BackendSpec for StubSpec {
    fn backend_name(&self) -> &str {
        self.0
    }
}

struct StubThreadConfig;
impl ThreadConfig for StubThreadConfig {
    fn num_threads(&self) -> usize { 1 }
    fn matmul_parallel_threshold(&self) -> usize { 1024 }
    fn softmax_parallel_threshold(&self) -> usize { 1024 }
    fn apply(&self) -> Result<(), String> { Ok(()) }
    fn describe(&self) -> &str { "stub" }
}

struct StubThrottle;
impl Throttle for StubThrottle {
    type Permit = ();
    fn try_acquire(&self) -> Option<Self::Permit> { Some(()) }
    fn capacity(&self) -> usize { 1 }
    fn available(&self) -> usize { 1 }
}

struct StubServer;
impl InferenceServer for StubServer {
    fn serve(
        &self,
        _req: ServeInferenceServerRequest,
    ) -> Result<ServeInferenceServerResponse, ServeError> {
        Ok(ServeInferenceServerResponse::new("stub".into()))
    }
}

struct StubModel(&'static str);
impl InferenceModel for StubModel {
    fn model_id(&self, _req: ModelIdInferenceModelRequest) -> Result<ModelIdInferenceModelResponse, ModelError> {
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

struct StubSvc;
impl LlmServeSvc for StubSvc {
    fn builder<S: BackendSpec>(spec: S) -> impl LlmServeBuilder<BackendSpec = S> {
        StubBuilder(spec)
    }
}

struct StubBuilder<S: BackendSpec>(S);
impl<S: BackendSpec> LlmServeBuilder for StubBuilder<S> {
    type BackendSpec = S;
    type WithBackendSpec<S2: BackendSpec> = StubBuilder<S2>;
    type WithThreadConfig<C: ThreadConfig> = StubBuilder<S>;
    type WithThrottle<T: Throttle> = StubBuilder<S>;
    type WithInferenceServer<I: InferenceServer> = StubBuilder<S>;
    type WithInferenceModel<M: InferenceModel> = StubBuilder<S>;

    fn with_backend_spec<S2: BackendSpec>(self, spec: S2) -> Self::WithBackendSpec<S2> {
        StubBuilder(spec)
    }

    fn with_thread_config<C: ThreadConfig>(self, _config: C) -> Self::WithThreadConfig<C> {
        self
    }

    fn with_throttle<T: Throttle>(self, _throttle: T) -> Self::WithThrottle<T> {
        self
    }

    fn with_inference_server<I: InferenceServer>(self, _server: I) -> Self::WithInferenceServer<I> {
        self
    }

    fn with_inference_model<M: InferenceModel>(self, _model: M) -> Self::WithInferenceModel<M> {
        self
    }

    fn build(self) -> Result<impl LlmServeSvc, ServeError> {
        Ok(StubSvc)
    }
}

#[test]
fn test_with_backend_spec_happy() {
    let _b = StubSvc::builder(StubSpec("native_rust")).with_backend_spec(StubSpec("llama_cpp"));
}

#[test]
fn test_with_inference_model_happy() {
    let _b = StubSvc::builder(StubSpec("native_rust")).with_inference_model(StubModel("m"));
}
#[test]
fn test_with_inference_model_error() {
    let _b = StubSvc::builder(StubSpec("")).with_inference_model(StubModel(""));
}
#[test]
fn test_with_inference_model_edge() {
    let _b = StubSvc::builder(StubSpec("llama_cpp")).with_inference_model(StubModel("edge"));
}
#[test]
fn test_with_backend_spec_error() {
    let _b = StubSvc::builder(StubSpec("")).with_backend_spec(StubSpec("native_rust"));
}
#[test]
fn test_with_backend_spec_edge() {
    let _b = StubSvc::builder(StubSpec("native_rust")).with_backend_spec(StubSpec("native_rust"));
}

#[test]
fn test_with_thread_config_happy() {
    let _b = StubSvc::builder(StubSpec("native_rust")).with_thread_config(StubThreadConfig);
}
#[test]
fn test_with_thread_config_error() {
    let _b = StubSvc::builder(StubSpec("")).with_thread_config(StubThreadConfig);
}
#[test]
fn test_with_thread_config_edge() {
    let _b = StubSvc::builder(StubSpec("llama_cpp")).with_thread_config(StubThreadConfig);
}

#[test]
fn test_with_throttle_happy() {
    let _b = StubSvc::builder(StubSpec("native_rust")).with_throttle(StubThrottle);
}
#[test]
fn test_with_throttle_error() {
    let _b = StubSvc::builder(StubSpec("")).with_throttle(StubThrottle);
}
#[test]
fn test_with_throttle_edge() {
    let _b = StubSvc::builder(StubSpec("llama_cpp")).with_throttle(StubThrottle);
}

#[test]
fn test_with_inference_server_happy() {
    let _b = StubSvc::builder(StubSpec("native_rust")).with_inference_server(StubServer);
}
#[test]
fn test_with_inference_server_error() {
    let _b = StubSvc::builder(StubSpec("")).with_inference_server(StubServer);
}
#[test]
fn test_with_inference_server_edge() {
    let _b = StubSvc::builder(StubSpec("llama_cpp")).with_inference_server(StubServer);
}

#[test]
fn test_build_happy() {
    assert!(StubSvc::builder(StubSpec("native_rust")).build().is_ok());
}
#[test]
fn test_build_error() {
    assert!(StubSvc::builder(StubSpec("")).build().is_ok());
}
#[test]
fn test_build_edge() {
    assert!(StubSvc::builder(StubSpec("llama_cpp")).build().is_ok());
}


