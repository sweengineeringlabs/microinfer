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
fn test_serve_e2e_happy() {
    let built = SpiLlmServeSvc::builder(StubServer("e2e")).build();
    let resp = built
        .serve(ServeInferenceServerRequest::new(None, None, None))
        .unwrap();
    assert_eq!(resp.model_id(), "e2e");
}

#[test]
fn test_serve_e2e_error() {
    let built = SpiLlmServeSvc::builder(StubServer("")).build();
    assert!(
        built
            .serve(ServeInferenceServerRequest::new(None, None, None))
            .is_err()
    );
}

#[test]
fn test_serve_e2e_edge() {
    let built = SpiLlmServeSvc::builder(StubServer("a")).build();
    let resp = built
        .serve(ServeInferenceServerRequest::new(None, Some("127.0.0.1".into()), Some(8080)))
        .unwrap();
    assert_eq!(resp.model_id().len(), 1);
}
