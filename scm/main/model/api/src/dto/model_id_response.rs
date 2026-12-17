/// Response for [`crate::InferenceModel::model_id`].
///
/// ```compile_fail
/// use microinfer_model_api::ModelIdInferenceModelResponse;
/// let _ = ModelIdInferenceModelResponse { id: String::new() };
/// ```
#[derive(Debug)]
pub struct ModelIdInferenceModelResponse {
    id: String,
}

impl ModelIdInferenceModelResponse {
    /// Construct a new response.
    pub fn new(id: String) -> Self {
        Self { id }
    }

    /// Borrow the model identifier.
    pub fn id(&self) -> &str {
        &self.id
    }
}

