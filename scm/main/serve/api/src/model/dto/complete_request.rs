use super::super::vo::ModelCompletionConfig;

/// Request for [`crate::model::InferenceModel::complete`].
#[derive(Debug, Clone, Copy)]
pub struct CompleteInferenceModelRequest<'a> {
    prompt: &'a str,
    config: ModelCompletionConfig,
}

impl<'a> CompleteInferenceModelRequest<'a> {
    /// Construct a new completion request.
    pub fn new(prompt: &'a str, config: ModelCompletionConfig) -> Self {
        Self { prompt, config }
    }

    /// Input prompt.
    pub fn prompt(&self) -> &'a str {
        self.prompt
    }

    /// Sampling configuration.
    pub fn config(&self) -> &ModelCompletionConfig {
        &self.config
    }
}
