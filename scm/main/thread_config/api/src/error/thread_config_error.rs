use thiserror::Error;

/// Error returned by [`crate::ThreadConfig`] operations.
#[derive(Debug, Error)]
pub enum ThreadConfigError {
    /// Invalid thread count or pool initialization failure.
    #[error("thread configuration error: {0}")]
    Config(String),
}
