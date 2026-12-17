/// Error returned by server theme operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerError {
    /// Invalid server configuration.
    InvalidServer(String),
}

impl core::fmt::Display for ServerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidServer(msg) => write!(f, "invalid server: {msg}"),
        }
    }
}

impl core::error::Error for ServerError {}
