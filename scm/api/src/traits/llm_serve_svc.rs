use crate::builder::LlmServeBuilder;
use crate::traits::BackendSpec;

/// Domain service contract for `llmserve`.
pub trait LlmServeSvc: Send + Sync {
    /// Create a builder seeded with a [`BackendSpec`] capability.
    fn builder<S: BackendSpec>(spec: S) -> impl LlmServeBuilder<BackendSpec = S>;
}
