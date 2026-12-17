/// Response for [`crate::InferenceModel::encode`].
///
/// ```compile_fail
/// use microinfer_model_api::EncodeInferenceModelResponse;
/// let _ = EncodeInferenceModelResponse { tokens: Vec::new() };
/// ```
#[derive(Debug)]
pub struct EncodeInferenceModelResponse {
    tokens: Vec<u32>,
}

impl EncodeInferenceModelResponse {
    /// Construct a new encode response.
    pub fn new(tokens: Vec<u32>) -> Self {
        Self { tokens }
    }

    /// Encoded token IDs.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

