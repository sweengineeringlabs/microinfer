use microinfer_runtime_api::{
    InferenceServer, ServeError, ServeInferenceServerRequest, ServeInferenceServerResponse,
};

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
fn test_serve_happy() {
    let resp = StubServer("ok")
        .serve(ServeInferenceServerRequest::new(None, None, None))
        .unwrap();
    assert_eq!(resp.model_id(), "ok");
}

#[test]
fn test_serve_error() {
    assert!(
        StubServer("")
            .serve(ServeInferenceServerRequest::new(None, None, None))
            .is_err()
    );
}

#[test]
fn test_serve_edge() {
    let resp = StubServer("a")
        .serve(ServeInferenceServerRequest::new(
            Some("m".into()),
            Some("127.0.0.1".into()),
            Some(8080),
        ))
        .unwrap();
    assert_eq!(resp.model_id().len(), 1);
}
