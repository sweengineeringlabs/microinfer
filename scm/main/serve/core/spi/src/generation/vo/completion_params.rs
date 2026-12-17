use super::ToolCallConstraint;
use std::time::Instant;

/// Per-request sampling/decode parameters.
///
/// Model-level defaults (EOS/BOS token IDs, chat template, context length,
/// optimization profile) are owned by the completer implementation and are
/// NOT part of this struct — they don't vary per request.
#[derive(Debug, Clone)]
pub struct CompletionParams {
    /// Sampling temperature. `0.0` selects greedy decoding.
    pub temperature: f32,
    /// Maximum number of tokens to generate (excluding the prompt).
    pub max_tokens: usize,
    /// Optional top-k sampling cutoff.
    pub top_k: Option<usize>,
    /// Optional top-p (nucleus) sampling cutoff.
    pub top_p: Option<f32>,
    /// Optional repetition penalty factor.
    pub repetition_penalty: Option<f32>,
    /// Optional wall-clock deadline. Decode halts when reached.
    pub deadline: Option<Instant>,
    /// Optional n-gram size for greedy prompt-lookup speculative decoding.
    pub spec_ngram: Option<usize>,
    /// Optional logit-level tool-call tag/closure guard.
    pub tool_constraint: Option<ToolCallConstraint>,
}

impl CompletionParams {
    /// Construct with the minimum required fields and no sampling cutoffs.
    pub fn new(temperature: f32, max_tokens: usize) -> Self {
        Self {
            temperature,
            max_tokens,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            deadline: None,
            spec_ngram: None,
            tool_constraint: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_completion_params_new_sets_required_fields_only() {
        let p = CompletionParams::new(0.7, 128);
        assert_eq!(p.temperature, 0.7);
        assert_eq!(p.max_tokens, 128);
        assert!(p.top_k.is_none());
        assert!(p.top_p.is_none());
        assert!(p.repetition_penalty.is_none());
        assert!(p.deadline.is_none());
        assert!(p.spec_ngram.is_none());
    }

    #[test]
    fn test_completion_params_clone_preserves_all_fields() {
        let p = CompletionParams {
            temperature: 0.5,
            max_tokens: 64,
            top_k: Some(40),
            top_p: Some(0.9),
            repetition_penalty: Some(1.1),
            deadline: None,
            spec_ngram: Some(3),
            tool_constraint: Some(ToolCallConstraint {
                enforce_tag_closure: true,
                require_tool_call: false,
            }),
        };
        let q = p.clone();
        assert_eq!(q.temperature, 0.5);
        assert_eq!(q.max_tokens, 64);
        assert_eq!(q.top_k, Some(40));
        assert_eq!(q.top_p, Some(0.9));
        assert_eq!(q.repetition_penalty, Some(1.1));
        assert_eq!(q.spec_ngram, Some(3));
    }
}
