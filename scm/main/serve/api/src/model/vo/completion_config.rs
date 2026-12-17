use std::time::Instant;

/// Sampling and generation configuration for [`crate::model::InferenceModel`].
#[derive(Debug, Clone, Copy)]
pub struct ModelCompletionConfig {
    temperature: f32,
    max_tokens: usize,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    deadline: Option<Instant>,
    spec_ngram: Option<usize>,
    tool_xml: bool,
    tool_required: bool,
}

impl Default for ModelCompletionConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            max_tokens: 256,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.0,
            deadline: None,
            spec_ngram: None,
            tool_xml: false,
            tool_required: false,
        }
    }
}

impl ModelCompletionConfig {
    /// Construct a validated completion config.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        temperature: f32,
        max_tokens: usize,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        deadline: Option<Instant>,
        spec_ngram: Option<usize>,
        tool_xml: bool,
        tool_required: bool,
    ) -> Result<Self, String> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err("temperature must be finite and >= 0.0".into());
        }
        if max_tokens == 0 {
            return Err("max_tokens must be >= 1".into());
        }
        Ok(Self {
            temperature,
            max_tokens,
            top_k,
            top_p,
            repetition_penalty,
            deadline,
            spec_ngram,
            tool_xml,
            tool_required,
        })
    }

    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }

    pub fn top_p(&self) -> f32 {
        self.top_p
    }

    pub fn repetition_penalty(&self) -> f32 {
        self.repetition_penalty
    }

    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    pub fn spec_ngram(&self) -> Option<usize> {
        self.spec_ngram
    }

    pub fn tool_xml(&self) -> bool {
        self.tool_xml
    }

    pub fn tool_required(&self) -> bool {
        self.tool_required
    }
}
