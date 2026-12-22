/// Response DTO for [`InferenceServer::serve`](crate::server::InferenceServer::serve).
///
/// ```compile_fail
/// use microinfer_runtime_api::server::ServeInferenceServerResponse;
/// let _ = ServeInferenceServerResponse { model_id: String::new() };
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct ServeInferenceServerResponse {
    model_id: String,
}

impl ServeInferenceServerResponse {
    /// Construct a [`ServeInferenceServerResponse`].
    pub fn new(model_id: String) -> Self {
        Self { model_id }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }
}
