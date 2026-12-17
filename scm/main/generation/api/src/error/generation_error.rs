use thiserror::Error;

pub type GenerationResult<T> = Result<T, GenerationError>;

#[derive(Error, Debug)]
pub enum GenerationError {
    #[error("Backend error: {0}")]
    Backend(#[from] Box<dyn core::error::Error + Send + Sync>),

    #[error("Generation error: {0}")]
    Generation(String),
}
