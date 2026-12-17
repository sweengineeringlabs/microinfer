/// Response for [`crate::InferenceModel::complete_turn_stream`].
///
/// ```compile_fail
/// use microinfer_model_api::CompleteTurnStreamInferenceModelResponse;
/// let _ = CompleteTurnStreamInferenceModelResponse { text: String::new() };
/// ```
#[derive(Debug)]
pub struct CompleteTurnStreamInferenceModelResponse {
    text: String,
}

impl CompleteTurnStreamInferenceModelResponse {
    /// Construct a new streaming chat turn response.
    pub fn new(text: String) -> Self {
        Self { text }
    }

    /// Generated text.
    pub fn text(&self) -> &str {
        &self.text
    }
}

