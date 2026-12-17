use super::ToolCallConstraint;
use crate::error::{GenerationError, GenerationResult};
use std::time::Instant;

/// Per-request sampling/decode parameters.
///
/// Model-level defaults (EOS/BOS token IDs, chat template, context length,
/// optimization profile) are owned by the completer implementation and are
/// NOT part of this struct — they don't vary per request.
#[derive(Debug, Clone)]
pub struct CompletionParams {
    /// Sampling temperature. `0.0` selects greedy decoding.
    temperature: f32,
    /// Maximum number of tokens to generate (excluding the prompt).
    max_tokens: usize,
    /// Optional top-k sampling cutoff.
    top_k: Option<usize>,
    /// Optional top-p (nucleus) sampling cutoff.
    top_p: Option<f32>,
    /// Optional repetition penalty factor.
    repetition_penalty: Option<f32>,
    /// Optional wall-clock deadline. Decode halts when reached.
    deadline: Option<Instant>,
    /// Optional n-gram size for greedy prompt-lookup speculative decoding.
    spec_ngram: Option<usize>,
    /// Optional logit-level tool-call tag/closure guard.
    tool_constraint: Option<ToolCallConstraint>,
}

impl CompletionParams {
    /// Construct with the minimum required fields and no sampling cutoffs.
    pub fn try_new(temperature: f32, max_tokens: usize) -> GenerationResult<Self> {
        if temperature < 0.0 || temperature.is_nan() {
            return Err(GenerationError::Generation(format!(
                "temperature must be >= 0.0, got {temperature}"
            )));
        }
        Ok(Self {
            temperature,
            max_tokens,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            deadline: None,
            spec_ngram: None,
            tool_constraint: None,
        })
    }

    /// Construct with all fields specified.
    pub fn from_parts(
        temperature: f32,
        max_tokens: usize,
        top_k: Option<usize>,
        top_p: Option<f32>,
        repetition_penalty: Option<f32>,
        deadline: Option<Instant>,
        spec_ngram: Option<usize>,
        tool_constraint: Option<ToolCallConstraint>,
    ) -> Self {
        Self {
            temperature,
            max_tokens,
            top_k,
            top_p,
            repetition_penalty,
            deadline,
            spec_ngram,
            tool_constraint,
        }
    }

    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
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

    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    pub fn spec_ngram(&self) -> Option<usize> {
        self.spec_ngram
    }

    pub fn tool_constraint(&self) -> Option<&ToolCallConstraint> {
        self.tool_constraint.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_completion_params_new_sets_required_fields_only() {
        let p = CompletionParams::try_new(0.7, 128).unwrap();
        assert_eq!(p.temperature(), 0.7);
        assert_eq!(p.max_tokens(), 128);
        assert!(p.top_k().is_none());
        assert!(p.top_p().is_none());
        assert!(p.repetition_penalty().is_none());
        assert!(p.deadline().is_none());
        assert!(p.spec_ngram().is_none());
    }

    #[test]
    fn test_completion_params_clone_preserves_all_fields() {
        let p = CompletionParams::from_parts(
            0.5,
            64,
            Some(40),
            Some(0.9),
            Some(1.1),
            None,
            Some(3),
            Some(ToolCallConstraint::try_new(true, false).unwrap()),
        );
        let q = p.clone();
        assert_eq!(q.temperature(), 0.5);
        assert_eq!(q.max_tokens(), 64);
        assert_eq!(q.top_k(), Some(40));
        assert_eq!(q.top_p(), Some(0.9));
        assert_eq!(q.repetition_penalty(), Some(1.1));
        assert_eq!(q.spec_ngram(), Some(3));
    }
}
