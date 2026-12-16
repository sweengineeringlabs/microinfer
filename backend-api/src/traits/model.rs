use inference_generation::TextCompleter;
use llmmodel_layers::PoolingStrategy;
use llmmodel_model::ModelResult;
use llmmodel_tokenizer::Tokenizer;

/// Interface for a loaded model instance ready for inference.
pub trait Model: Send + Sync {
    /// Model identifier (e.g. HuggingFace model ID or GGUF filename).
    fn model_id(&self) -> &str;

    /// Open a per-request text completer.
    fn open_text_completer(&self) -> Box<dyn TextCompleter + '_>;

    /// Access the tokenizer.
    fn tokenizer(&self) -> &dyn Tokenizer;

    /// Compute a pooled embedding for a single tokenized input.
    fn embed(&self, token_ids: &[u32], strategy: PoolingStrategy) -> ModelResult<Vec<f32>>;
}
