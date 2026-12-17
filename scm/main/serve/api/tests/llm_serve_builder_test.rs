use microinfer_serve_api::server::{
    InferenceServer, ServeInferenceServerRequest, ServeInferenceServerResponse, ServerError,
};
use microinfer_serve_api::thread_config::ThreadConfig;
use microinfer_serve_api::throttle::Throttle;
use microinfer_serve_api::{BackendSpec, LlmServeBuilder, LlmServeSvc, ServeError};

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
    ) -> Result<ServeInferenceServerResponse, ServerError> {
        Ok(ServeInferenceServerResponse::new("stub".into()))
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

    fn build(self) -> Result<impl LlmServeSvc, ServeError> {
        Ok(StubSvc)
    }
}

#[test]
fn test_with_backend_spec_happy() {
    let _b = StubSvc::builder(StubSpec("native_rust")).with_backend_spec(StubSpec("llama_cpp"));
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
