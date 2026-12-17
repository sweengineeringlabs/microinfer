/// Response for [`crate::model::InferenceModel::complete_stream`].
///
/// ```compile_fail
/// use microinfer_serve_api::model::CompleteStreamInferenceModelResponse;
/// let _ = CompleteStreamInferenceModelResponse { text: String::new() };
/// ```
#[derive(Debug)]
pub struct CompleteStreamInferenceModelResponse {
    text: String,
}

impl CompleteStreamInferenceModelResponse {
    /// Construct a new streaming completion response.
    pub fn new(text: String) -> Self {
        Self { text }
    }

    /// Generated text.
    pub fn text(&self) -> &str {
        &self.text
    }
}
