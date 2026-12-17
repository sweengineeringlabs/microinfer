use thiserror::Error;

/// Error returned by [`crate::model::InferenceModel`] operations.
#[derive(Debug, Error)]
pub enum ModelError {
    /// Tokenization or detokenization error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Inference, embedding, or backend execution error.
    #[error("model error: {0}")]
    Execution(String),
}
