use super::super::dto::{ServeInferenceServerRequest, ServeInferenceServerResponse};
use super::super::error::ServerError;

/// Inference HTTP server contract.
pub trait InferenceServer: Send + Sync {
    /// Start the inference HTTP server.
    fn serve(
        &self,
        req: ServeInferenceServerRequest,
    ) -> Result<ServeInferenceServerResponse, ServerError>;
}
