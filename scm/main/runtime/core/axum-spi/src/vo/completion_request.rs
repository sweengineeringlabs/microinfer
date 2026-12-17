use serde::Deserialize;

/// OpenAI-legacy text completion request — `/v1/completions`.
#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    model: String,
    prompt: String,
    #[serde(default = "CompletionRequest::default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "CompletionRequest::default_temperature")]
    temperature: f32,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
}

impl CompletionRequest {
    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn prompt(&self) -> &str {
        &self.prompt
    }

    pub fn into_prompt(self) -> String {
        self.prompt
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    pub fn top_k(&self) -> Option<usize> {
        self.top_k
    }

    pub fn top_p(&self) -> Option<f32> {
        self.top_p
    }

    pub fn repetition_penalty(&self) -> Option<f32> {
        self.repetition_penalty
    }

    pub fn default_max_tokens() -> usize {
        4096
    }

    pub fn default_temperature() -> f32 {
        0.8
    }
}


