use thiserror::Error;

/// Error returned by [`crate::PrefixCache`] and [`crate::PrefixCacheBuilder`] operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PrefixCacheError {
    /// Invalid cache capacity or configuration.
    #[error("prefix cache error: {0}")]
    InvalidConfig(String),
}
