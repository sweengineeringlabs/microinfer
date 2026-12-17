use microinfer_serve_api::server::{
    InferenceServer, ServeInferenceServerRequest, ServeInferenceServerResponse, ServerError,
};

struct MockServer;
impl InferenceServer for MockServer {
    fn serve(
        &self,
        req: ServeInferenceServerRequest,
    ) -> Result<ServeInferenceServerResponse, ServerError> {
        if req.model_override() == Some("") {
            return Err(ServerError::Config("empty model".into()));
        }
        Ok(ServeInferenceServerResponse::new(
            req.model_override().unwrap_or("default").to_string(),
        ))
    }
}

#[test]
fn test_serve_happy() {
    let res = MockServer
        .serve(ServeInferenceServerRequest::new(None, None, None))
        .unwrap();
    assert_eq!(res.model_id(), "default");
}

#[test]
fn test_serve_error() {
    assert!(
        MockServer
            .serve(ServeInferenceServerRequest::new(Some("".into()), None, None))
            .is_err()
    );
}

#[test]
fn test_serve_edge() {
    let res = MockServer
        .serve(ServeInferenceServerRequest::new(
            Some("m".into()),
            Some("127.0.0.1".into()),
            Some(8080),
        ))
        .unwrap();
    assert_eq!(res.model_id(), "m");
}
