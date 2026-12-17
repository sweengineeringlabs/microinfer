/// Request for [`crate::model::InferenceModel::model_id`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelIdInferenceModelRequest;

impl ModelIdInferenceModelRequest {
    /// Construct a new request.
    pub fn new() -> Self {
        Self
    }
}
