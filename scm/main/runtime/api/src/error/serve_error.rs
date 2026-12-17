/// Result alias for `llmserve` domain contract operations.
pub type ServeResult<T> = Result<T, ServeError>;

/// Errors returned by `llmserve` domain contract validation and assembly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeError {
    /// Invalid backend configuration or assembly state.
    InvalidSpec(String),
    /// Configuration or model loading failure.
    Config(String),
    /// Runtime or backend execution failure.
    Backend(String),
}

impl core::fmt::Display for ServeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidSpec(msg) => write!(f, "invalid serve spec: {msg}"),
            Self::Config(msg) => write!(f, "serve config error: {msg}"),
            Self::Backend(msg) => write!(f, "serve backend error: {msg}"),
        }
    }
}

impl core::error::Error for ServeError {}


