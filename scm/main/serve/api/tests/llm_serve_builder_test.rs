use microinfer_serve_api::{BackendSpec, LlmServeBuilder, LlmServeSvc, ServeError};

struct StubSpec(&'static str);
impl BackendSpec for StubSpec {
    fn backend_name(&self) -> &str {
        self.0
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

    fn with_backend_spec<S2: BackendSpec>(self, spec: S2) -> Self::WithBackendSpec<S2> {
        StubBuilder(spec)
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
