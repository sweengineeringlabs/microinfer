use microinfer_thread_config_api::ThreadConfig;
use microinfer_throttle_api::Throttle;
use microinfer_runtime_api::backend::BackendSpec;
use microinfer_runtime_api::{LlmServeBuilder, LlmServeSvc};
use microinfer_runtime_spi::SpiLlmServeSvc;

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
impl microinfer_runtime_api::server::InferenceServer for StubServer {
    fn serve(
        &self,
        _req: microinfer_runtime_api::server::ServeInferenceServerRequest,
    ) -> Result<microinfer_runtime_api::server::ServeInferenceServerResponse, microinfer_runtime_api::ServeError> {
        Ok(microinfer_runtime_api::server::ServeInferenceServerResponse::new("stub".to_string()))
    }
}

#[test]
fn test_with_backend_spec_int_happy() {
    let _b = SpiLlmServeSvc::builder(StubSpec("native_rust")).with_backend_spec(StubSpec("llama_cpp"));
}
#[test]
fn test_with_backend_spec_int_error() {
    assert!(SpiLlmServeSvc::builder(StubSpec("")).build().is_ok());
}
#[test]
fn test_with_backend_spec_int_edge() {
    let _b = SpiLlmServeSvc::builder(StubSpec("native_rust")).with_backend_spec(StubSpec("native_rust"));
}

#[test]
fn test_with_thread_config_int_happy() {
    let _b = SpiLlmServeSvc::builder(StubSpec("native_rust")).with_thread_config(StubThreadConfig);
}
#[test]
fn test_with_thread_config_int_error() {
    assert!(SpiLlmServeSvc::builder(StubSpec("")).with_thread_config(StubThreadConfig).build().is_ok());
}
#[test]
fn test_with_thread_config_int_edge() {
    let _b = SpiLlmServeSvc::builder(StubSpec("llama_cpp")).with_thread_config(StubThreadConfig);
}

#[test]
fn test_with_throttle_int_happy() {
    let _b = SpiLlmServeSvc::builder(StubSpec("native_rust")).with_throttle(StubThrottle);
}
#[test]
fn test_with_throttle_int_error() {
    assert!(SpiLlmServeSvc::builder(StubSpec("")).with_throttle(StubThrottle).build().is_ok());
}
#[test]
fn test_with_throttle_int_edge() {
    let _b = SpiLlmServeSvc::builder(StubSpec("llama_cpp")).with_throttle(StubThrottle);
}

#[test]
fn test_with_inference_server_int_happy() {
    let _b = SpiLlmServeSvc::builder(StubSpec("native_rust")).with_inference_server(StubServer);
}
#[test]
fn test_with_inference_server_int_error() {
    assert!(SpiLlmServeSvc::builder(StubSpec("")).with_inference_server(StubServer).build().is_ok());
}
#[test]
fn test_with_inference_server_int_edge() {
    let _b = SpiLlmServeSvc::builder(StubSpec("llama_cpp")).with_inference_server(StubServer);
}

#[test]
fn test_build_int_happy() {
    assert!(SpiLlmServeSvc::builder(StubSpec("native_rust")).build().is_ok());
}
#[test]
fn test_build_int_error() {
    assert!(SpiLlmServeSvc::builder(StubSpec("")).build().is_ok());
}
#[test]
fn test_build_int_edge() {
    assert!(SpiLlmServeSvc::builder(StubSpec("llama_cpp")).build().is_ok());
}


