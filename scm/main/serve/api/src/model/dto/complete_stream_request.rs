use std::sync::mpsc::Sender;

use super::super::vo::ModelCompletionConfig;

/// Request for [`crate::model::InferenceModel::complete_stream`].
#[derive(Debug)]
pub struct CompleteStreamInferenceModelRequest<'a> {
    prompt: &'a str,
    config: ModelCompletionConfig,
    token_tx: Sender<u32>,
}

impl<'a> CompleteStreamInferenceModelRequest<'a> {
    /// Construct a new streaming completion request.
    pub fn new(prompt: &'a str, config: ModelCompletionConfig, token_tx: Sender<u32>) -> Self {
        Self {
            prompt,
            config,
            token_tx,
        }
    }

    /// Input prompt.
    pub fn prompt(&self) -> &'a str {
        self.prompt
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
