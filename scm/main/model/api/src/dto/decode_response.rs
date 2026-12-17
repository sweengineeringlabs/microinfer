/// Response for [`crate::InferenceModel::decode`].
///
/// ```compile_fail
/// use microinfer_model_api::DecodeInferenceModelResponse;
/// let _ = DecodeInferenceModelResponse { text: String::new() };
/// ```
#[derive(Debug)]
pub struct DecodeInferenceModelResponse {
    text: String,
}

impl DecodeInferenceModelResponse {
    /// Construct a new decode response.
    pub fn new(text: String) -> Self {
        Self { text }
    }

    /// Decoded text.
    pub fn text(&self) -> &str {
        &self.text
    }
}

