use microinfer_runtime_api::backend::BackendSpec;

struct StubSpec(&'static str);
impl BackendSpec for StubSpec {
    fn backend_name(&self) -> &str {
        self.0
    }
}

#[test]
fn test_backend_name_happy() {
    assert_eq!(StubSpec("native_rust").backend_name(), "native_rust");
}

#[test]
fn test_backend_name_error() {
    assert_eq!(StubSpec("").backend_name(), "");
}

#[test]
fn test_backend_name_edge() {
    assert_eq!(StubSpec("llama_cpp").backend_name(), "llama_cpp");
}


