use crate::traits::InferenceServer;

/// Builder contract for [`InferenceServer`].
pub trait LlmServeBuilder: Sized {
    /// Build the assembled [`InferenceServer`].
    fn build(self) -> impl InferenceServer;
}
