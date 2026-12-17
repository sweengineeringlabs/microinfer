/// Error returned by [`BackendSpec`](super::BackendSpec) validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    /// Invalid backend configuration.
    InvalidBackend(String),
}

impl core::fmt::Display for BackendError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidBackend(msg) => write!(f, "invalid backend: {msg}"),
        }
    }
}

impl core::error::Error for BackendError {}
