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
fn test_builder_int_happy() {
    let built = SpiLlmServeSvc::builder(StubServer("s-int")).build();
    assert_eq!(
        built
            .serve(ServeInferenceServerRequest::new(None, None, None))
            .unwrap()
            .model_id(),
        "s-int"
    );
}

#[test]
fn test_builder_int_error() {
    let built = SpiLlmServeSvc::builder(StubServer("")).build();
    assert!(
        built
            .serve(ServeInferenceServerRequest::new(None, None, None))
            .is_err()
    );
}

#[test]
fn test_builder_int_edge() {
    let built = SpiLlmServeSvc::builder(StubServer("w")).build();
    assert_eq!(
        built
            .serve(ServeInferenceServerRequest::new(None, None, None))
            .unwrap()
            .model_id()
            .len(),
        1
    );
}
