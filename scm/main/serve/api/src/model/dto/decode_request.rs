/// Request for [`crate::model::InferenceModel::decode`].
#[derive(Debug, Clone, Copy)]
pub struct DecodeInferenceModelRequest<'a> {
    tokens: &'a [u32],
}

impl<'a> DecodeInferenceModelRequest<'a> {
    /// Construct a new decode request.
    pub fn new(tokens: &'a [u32]) -> Self {
        Self { tokens }
    }

    /// Token IDs to detokenize.
    pub fn tokens(&self) -> &'a [u32] {
        self.tokens
    }
}
