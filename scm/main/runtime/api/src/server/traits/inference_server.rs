use crate::error::ServeError;
use crate::server::dto::{ServeInferenceServerRequest, ServeInferenceServerResponse};

/// Inference HTTP server contract.
pub trait InferenceServer: Send + Sync {
    /// Start the inference HTTP server.
    fn serve(
        &self,
        req: ServeInferenceServerRequest,
    ) -> Result<ServeInferenceServerResponse, ServeError>;
}
