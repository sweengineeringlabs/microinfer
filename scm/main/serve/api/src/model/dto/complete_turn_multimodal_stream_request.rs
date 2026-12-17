use std::sync::mpsc::Sender;

use super::super::vo::ModelCompletionConfig;

/// Request for [`crate::model::InferenceModel::complete_turn_multimodal_stream`].
#[derive(Debug)]
pub struct CompleteTurnMultimodalStreamInferenceModelRequest<'a> {
    messages: &'a [(&'a str, &'a str)],
    images: &'a [&'a [u8]],
    config: ModelCompletionConfig,
    token_tx: Sender<u32>,
}

impl<'a> CompleteTurnMultimodalStreamInferenceModelRequest<'a> {
    /// Construct a new multimodal streaming chat turn request.
    pub fn new(
        messages: &'a [(&'a str, &'a str)],
        images: &'a [&'a [u8]],
        config: ModelCompletionConfig,
        token_tx: Sender<u32>,
    ) -> Self {
        Self {
            messages,
            images,
            config,
            token_tx,
        }
    }

    /// Conversation messages `(role, content)`.
    pub fn messages(&self) -> &'a [(&'a str, &'a str)] {
        self.messages
    }

    /// Raw image payloads.
    pub fn images(&self) -> &'a [&'a [u8]] {
        self.images
    }

    /// Sampling configuration.
    pub fn config(&self) -> &ModelCompletionConfig {
        &self.config
    }

    /// Channel for streamed token IDs.
    pub fn token_tx(&self) -> &Sender<u32> {
        &self.token_tx
    }
}
