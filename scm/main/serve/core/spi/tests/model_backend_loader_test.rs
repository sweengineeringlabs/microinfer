use llmmodel_model::OptProfile;
use microinfer_serve_spi::{
    ModelBackend, ModelBackendLoader, ModelSource, ModelSpec, NativeRustBackendLoader,
};

#[test]
fn test_name_native_rust_happy() {
    let loader = NativeRustBackendLoader;
    assert_eq!(loader.name(), "native_rust");
}

#[test]
fn test_name_nonempty_error() {
    let loader = NativeRustBackendLoader;
    assert!(!loader.name().is_empty());
}

#[test]
fn test_name_via_trait_edge() {
    let loader: &dyn ModelBackendLoader = &NativeRustBackendLoader;
    assert_eq!(loader.name(), "native_rust");
}

#[test]
fn test_load_signature_happy() {
    let _: fn(
        &dyn ModelBackendLoader,
        &ModelSpec,
        OptProfile,
        &str,
    ) -> anyhow::Result<Box<dyn microinfer_serve_spi::Model>> =
        |loader, spec, profile, toml| loader.load(spec, profile, toml);
}

#[test]
fn test_load_missing_gguf_error() {
    let loader = NativeRustBackendLoader;
    let spec = ModelSpec::new(
        ModelBackend::NativeRust,
        ModelSource::Gguf,
        None,
        Some("/nonexistent/does_not_exist_12345.gguf".into()),
        None,
    );
    assert!(loader.load(&spec, OptProfile::Optimized, "").is_err());
}

#[test]
fn test_load_empty_spec_edge() {
    let loader = NativeRustBackendLoader;
    let spec = ModelSpec::new(ModelBackend::NativeRust, ModelSource::Gguf, None, None, None);
    assert!(loader.load(&spec, OptProfile::Baseline, "").is_err());
}
