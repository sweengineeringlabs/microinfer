use std::sync::mpsc::Sender;

use super::super::vo::ModelCompletionConfig;

/// Request for [`crate::model::InferenceModel::complete_turn_stream`].
#[derive(Debug)]
pub struct CompleteTurnStreamInferenceModelRequest<'a> {
    messages: &'a [(&'a str, &'a str)],
    config: ModelCompletionConfig,
    token_tx: Sender<u32>,
}

impl<'a> CompleteTurnStreamInferenceModelRequest<'a> {
    /// Construct a new streaming chat turn request.
    pub fn new(
        messages: &'a [(&'a str, &'a str)],
        config: ModelCompletionConfig,
        token_tx: Sender<u32>,
    ) -> Self {
        Self {
            messages,
            config,
            token_tx,
        }
    }

    /// Conversation messages `(role, content)`.
    pub fn messages(&self) -> &'a [(&'a str, &'a str)] {
        self.messages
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
