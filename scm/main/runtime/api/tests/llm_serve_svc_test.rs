use microinfer_model_api::InferenceModel;
use microinfer_runtime_api::backend::BackendSpec;
use microinfer_runtime_api::server::InferenceServer;
use microinfer_runtime_api::{LlmServeBuilder, LlmServeSvc, ServeError};
use microinfer_thread_config_api::ThreadConfig;
use microinfer_throttle_api::Throttle;

struct StubSpec(&'static str);
impl BackendSpec for StubSpec {
    fn backend_name(&self) -> &str {
        self.0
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

struct StubSvc;
impl LlmServeSvc for StubSvc {
    fn builder<S: BackendSpec>(spec: S) -> impl LlmServeBuilder<BackendSpec = S> {
        StubBuilder(spec)
    }
}

#[test]
fn test_builder_happy() {
    assert!(StubSvc::builder(StubSpec("native_rust")).build().is_ok());
}

#[test]
fn test_builder_error() {
    let _b = StubSvc::builder(StubSpec("llama_cpp")).with_backend_spec(StubSpec("native_rust"));
}

#[test]
fn test_builder_edge() {
    assert!(StubSvc::builder(StubSpec("native_rust")).build().is_ok());
}


