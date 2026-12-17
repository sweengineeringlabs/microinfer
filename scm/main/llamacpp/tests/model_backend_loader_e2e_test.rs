#[cfg(feature = "llama-cpp")]
mod enabled {
    use inference_backend_api::{ModelBackend, ModelBackendLoader, ModelSource, ModelSpec};
    use llmmodel_model::OptProfile;
    use llmserver_llamacpp::LlamaCppBackendLoader;

    #[test]
    fn test_name_happy() {
        assert_eq!(LlamaCppBackendLoader::default().name(), "llama_cpp");
    }

    #[test]
    fn test_name_error() {
        assert!(!LlamaCppBackendLoader::default().name().is_empty());
    }

    #[test]
    fn test_name_edge() {
        assert_ne!(LlamaCppBackendLoader::default().name(), "native_rust");
    }

    #[test]
    fn test_load_happy() {
        let spec = ModelSpec::new(
            ModelBackend::LlamaCpp,
            ModelSource::Gguf,
            None,
            Some("/nonexistent.gguf".into()),
            None,
        );
        assert!(LlamaCppBackendLoader::default()
            .load(&spec, OptProfile::Optimized, "")
            .is_err());
    }

    #[test]
    fn test_load_error() {
        let spec = ModelSpec::new(
            ModelBackend::LlamaCpp,
            ModelSource::Safetensors,
            Some("gpt2".into()),
            None,
            None,
        );
        assert!(LlamaCppBackendLoader::default()
            .load(&spec, OptProfile::Optimized, "")
            .is_err());
    }

    #[test]
    fn test_load_edge() {
        let spec = ModelSpec::new(ModelBackend::LlamaCpp, ModelSource::Gguf, None, None, None);
        assert!(LlamaCppBackendLoader::default()
            .load(&spec, OptProfile::Standard, "")
            .is_err());
    }
}
