use super::super::vo::PoolingMode;

/// Request for [`crate::model::InferenceModel::embed`].
#[derive(Debug, Clone, Copy)]
pub struct EmbedInferenceModelRequest<'a> {
    token_ids: &'a [u32],
    pooling: PoolingMode,
}

impl<'a> EmbedInferenceModelRequest<'a> {
    /// Construct a new embedding request.
    pub fn new(token_ids: &'a [u32], pooling: PoolingMode) -> Self {
        Self { token_ids, pooling }
    }

    /// Input token IDs.
    pub fn token_ids(&self) -> &'a [u32] {
        self.token_ids
    }

    /// Pooling strategy.
    pub fn pooling(&self) -> PoolingMode {
        self.pooling
    }
}
