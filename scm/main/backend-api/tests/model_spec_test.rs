use inference_backend::{ModelBackend, ModelSource, ModelSpec};

#[test]
fn test_model_spec_defaults_to_native_rust_backend_when_backend_key_absent() {
    let toml = r#"
        source = "safetensors"
        id = "x"
    "#;
    let spec: ModelSpec = toml::from_str(toml).unwrap();
    assert_eq!(spec.backend(), ModelBackend::NativeRust);
}

#[test]
fn test_model_spec_parses_native_rust_backend_explicit() {
    let toml = r#"
        backend = "native_rust"
        source = "safetensors"
        id = "x"
    "#;
    let spec: ModelSpec = toml::from_str(toml).unwrap();
    assert_eq!(spec.backend(), ModelBackend::NativeRust);
    assert_eq!(spec.source(), ModelSource::Safetensors);
    assert_eq!(spec.id(), Some("x"));
}

#[test]
fn test_model_spec_parses_llama_cpp_backend() {
    let toml = r#"
        backend = "llama_cpp"
        source = "gguf"
        path = "/tmp/model.gguf"
    "#;
    let spec: ModelSpec = toml::from_str(toml).unwrap();
    assert_eq!(spec.backend(), ModelBackend::LlamaCpp);
    assert_eq!(spec.source(), ModelSource::Gguf);
    assert_eq!(spec.path(), Some("/tmp/model.gguf"));
}
