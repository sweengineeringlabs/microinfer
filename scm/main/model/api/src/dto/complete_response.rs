/// Response for [`crate::InferenceModel::complete`].
///
/// ```compile_fail
/// use microinfer_model_api::CompleteInferenceModelResponse;
/// let _ = CompleteInferenceModelResponse { text: String::new() };
/// ```
#[derive(Debug)]
pub struct CompleteInferenceModelResponse {
    text: String,
}

impl CompleteInferenceModelResponse {
    /// Construct a new completion response.
    pub fn new(text: String) -> Self {
        Self { text }
    }

    /// Generated text.
    pub fn text(&self) -> &str {
        &self.text
    }
}

