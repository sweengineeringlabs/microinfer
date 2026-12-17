/// Response for [`crate::model::InferenceModel::embed`].
///
/// ```compile_fail
/// use microinfer_serve_api::model::EmbedInferenceModelResponse;
/// let _ = EmbedInferenceModelResponse { embedding: Vec::new() };
/// ```
#[derive(Debug)]
pub struct EmbedInferenceModelResponse {
    embedding: Vec<f32>,
}

impl EmbedInferenceModelResponse {
    /// Construct a new embedding response.
    pub fn new(embedding: Vec<f32>) -> Self {
        Self { embedding }
    }

    /// Borrow the embedding vector.
    pub fn embedding(&self) -> &[f32] {
        &self.embedding
    }
}
