use microinfer_runtime_api::{
    InferenceServer, LlmServeBuilder, LlmServeSvc, ServeError, ServeInferenceServerRequest,
    ServeInferenceServerResponse,
};

struct StubServer(&'static str);
impl InferenceServer for StubServer {
    fn serve(
        &self,
        _req: ServeInferenceServerRequest,
    ) -> Result<ServeInferenceServerResponse, ServeError> {
        if self.0.is_empty() {
            return Err(ServeError::Config("empty model".into()));
        }
        Ok(ServeInferenceServerResponse::new(self.0.into()))
    }
}

struct StubSvc;
impl LlmServeSvc for StubSvc {
    fn builder<I: InferenceServer + 'static>(server: I) -> impl LlmServeBuilder {
        StubBuilder(server)
    }
}

struct StubBuilder<I: InferenceServer>(I);
impl<I: InferenceServer> LlmServeBuilder for StubBuilder<I> {
    fn build(self) -> impl InferenceServer {
        self.0
    }
}

#[test]
fn test_build_happy() {
    let built = StubSvc::builder(StubServer("native_rust")).build();
    let resp = built
        .serve(ServeInferenceServerRequest::new(None, None, None))
        .unwrap();
    assert_eq!(resp.model_id(), "native_rust");
}

#[test]
fn test_build_error() {
    let built = StubSvc::builder(StubServer("")).build();
    assert!(
        built
            .serve(ServeInferenceServerRequest::new(None, None, None))
            .is_err()
    );
}

#[test]
fn test_build_edge() {
    let built = StubSvc::builder(StubServer("a")).build();
    let resp = built
        .serve(ServeInferenceServerRequest::new(
            Some("m".into()),
            Some("127.0.0.1".into()),
            Some(8080),
        ))
        .unwrap();
    assert_eq!(resp.model_id().len(), 1);
}
