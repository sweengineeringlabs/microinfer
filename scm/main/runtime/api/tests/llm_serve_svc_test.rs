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
            return Err(ServeError::Config("empty".into()));
        }
        Ok(ServeInferenceServerResponse::new(self.0.into()))
    }
}

struct StubBuilder<I: InferenceServer>(I);
impl<I: InferenceServer> LlmServeBuilder for StubBuilder<I> {
    fn build(self) -> impl InferenceServer {
        self.0
    }
}

struct StubSvc;
impl LlmServeSvc for StubSvc {
    fn builder<I: InferenceServer + 'static>(server: I) -> impl LlmServeBuilder {
        StubBuilder(server)
    }
}

#[test]
fn test_builder_happy() {
    let built = StubSvc::builder(StubServer("svc")).build();
    let resp = built
        .serve(ServeInferenceServerRequest::new(None, None, None))
        .unwrap();
    assert_eq!(resp.model_id(), "svc");
}

#[test]
fn test_builder_error() {
    let built = StubSvc::builder(StubServer("")).build();
    assert!(
        built
            .serve(ServeInferenceServerRequest::new(None, None, None))
            .is_err()
    );
}

#[test]
fn test_builder_edge() {
    let built = StubSvc::builder(StubServer("x")).build();
    let resp = built
        .serve(ServeInferenceServerRequest::new(None, None, Some(0)))
        .unwrap();
    assert_eq!(resp.model_id().len(), 1);
}
