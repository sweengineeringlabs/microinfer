use microinfer_runtime_api::{
    InferenceServer, LlmServeBuilder, LlmServeSvc, ServeError, ServeInferenceServerRequest,
    ServeInferenceServerResponse,
};
use microinfer_runtime_spi::SpiLlmServeSvc;

struct StubServer(&'static str);
impl InferenceServer for StubServer {
    fn serve(
        &self,
        _req: ServeInferenceServerRequest,
    ) -> Result<ServeInferenceServerResponse, ServeError> {
        if self.0.is_empty() {
            return Err(ServeError::Config("empty".into()));
        }
        Ok(ServeInferenceServerResponse::new(self.0.into()))
    }
}

#[test]
fn test_builder_e2e_happy() {
    let built = SpiLlmServeSvc::builder(StubServer("s-e2e")).build();
    assert_eq!(
        built
            .serve(ServeInferenceServerRequest::new(None, None, None))
            .unwrap()
            .model_id(),
        "s-e2e"
    );
}

#[test]
fn test_builder_e2e_error() {
    let built = SpiLlmServeSvc::builder(StubServer("")).build();
    assert!(
        built
            .serve(ServeInferenceServerRequest::new(None, None, None))
            .is_err()
    );
}

#[test]
fn test_builder_e2e_edge() {
    let built = SpiLlmServeSvc::builder(StubServer("q")).build();
    assert_eq!(
        built
            .serve(ServeInferenceServerRequest::new(None, None, None))
            .unwrap()
            .model_id()
            .len(),
        1
    );
}
