/// Response for [`crate::InferenceModel::complete_turn_multimodal_stream`].
///
/// ```compile_fail
/// use microinfer_model_api::CompleteTurnMultimodalStreamInferenceModelResponse;
/// let _ = CompleteTurnMultimodalStreamInferenceModelResponse { text: String::new() };
/// ```
#[derive(Debug)]
pub struct CompleteTurnMultimodalStreamInferenceModelResponse {
    text: String,
}

impl CompleteTurnMultimodalStreamInferenceModelResponse {
    /// Construct a new multimodal streaming chat turn response.
    pub fn new(text: String) -> Self {
        Self { text }
    }

    /// Generated text.
    pub fn text(&self) -> &str {
        &self.text
    }
}

