use microinfer_runtime_api::backend::BackendSpec;
use microinfer_runtime_api::{LlmServeBuilder, LlmServeSvc};
use microinfer_runtime_spi::SpiLlmServeSvc;

struct StubSpec(&'static str);
impl BackendSpec for StubSpec {
    fn backend_name(&self) -> &str {
        self.0
    }
}

#[test]
fn test_builder_e2e_happy() {
    assert!(SpiLlmServeSvc::builder(StubSpec("native_rust")).build().is_ok());
}

#[test]
fn test_builder_e2e_error() {
    let _b = SpiLlmServeSvc::builder(StubSpec("")).with_backend_spec(StubSpec("native_rust"));
}

#[test]
fn test_builder_e2e_edge() {
    assert!(SpiLlmServeSvc::builder(StubSpec("llama_cpp")).build().is_ok());
}


