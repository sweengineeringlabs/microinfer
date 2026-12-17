use thiserror::Error;

/// Errors returned by [`InferenceServer`](crate::server::InferenceServer).
#[derive(Error, Debug)]
pub enum ServerError {
    #[error("Server backend error: {0}")]
    Backend(#[from] Box<dyn core::error::Error + Send + Sync>),

    #[error("Invalid server configuration: {0}")]
    Config(String),
}
