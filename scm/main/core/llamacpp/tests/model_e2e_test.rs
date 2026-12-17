#[cfg(feature = "llama-cpp")]
mod enabled {
    use inference_backend_api::Model;

    fn _assert_object_safe(_m: &dyn Model) {}

    #[test]
    fn test_model_id() {}

    #[test]
    fn test_open_text_completer() {}

    #[test]
    fn test_tokenizer() {}

    #[test]
    fn test_embed() {}
}
