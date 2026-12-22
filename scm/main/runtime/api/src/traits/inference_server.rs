use crate::dto::{ServeInferenceServerRequest, ServeInferenceServerResponse};
use crate::error::ServeError;

/// Inference HTTP server contract.
pub trait InferenceServer: Send + Sync {
    /// Start the inference HTTP server.
    fn serve(
        &self,
        req: ServeInferenceServerRequest,
    ) -> Result<ServeInferenceServerResponse, ServeError>;
}
