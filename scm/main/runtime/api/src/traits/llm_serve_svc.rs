use crate::builder::LlmServeBuilder;
use crate::traits::InferenceServer;

/// Domain service contract for `runtime`.
pub trait LlmServeSvc: Send + Sync {
    /// Create a builder seeded with an [`InferenceServer`] capability.
    fn builder<I: InferenceServer + 'static>(server: I) -> impl LlmServeBuilder;
}
