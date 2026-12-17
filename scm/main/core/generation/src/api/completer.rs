//! Text-completion contract — the backend-agnostic surface the daemon
//! calls to produce text from a model.
//!
//! This trait replaces the concrete `Generator` struct at the daemon-model
//! boundary. `Generator` remains available for direct consumers (CLI,
//! examples) that build it explicitly; the trait exists so that alternative
//! backends (llama.cpp, remote HTTP proxies, mocks) can satisfy the same
//! daemon contract without leaking our concrete `Tensor` or `KVCache`
//! types across the boundary.

use crate::api::error::{GenerationError, GenerationResult};
use std::time::Instant;

/// Logit-level constraint for tool-call emission during decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallConstraint {
    /// Mask EOS / end-of-turn tokens while a `<tool_call>` block is open and
    /// not yet closed with `</tool_call>`.
    pub enforce_tag_closure: bool,
    /// Mask EOS / end-of-turn tokens until at least one complete
    /// `<tool_call>...</tool_call>` block has been emitted.
    pub require_tool_call: bool,
}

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

/// Produces text from a language model.
///
/// Implementors own their own decode state (KV cache, sampler, tokenizer
/// bindings) internally — none of those types cross the trait surface.
/// Methods take `&mut self` because decoding mutates internal state;
/// callbacks are `&mut dyn FnMut` rather than a generic `F: FnMut` to keep
/// the trait `dyn`-compatible.
pub trait TextCompleter: Send {
    /// Generate a completion for a raw prompt. Returns the full generated
    /// text (without the prompt).
    fn complete(
        &mut self,
        prompt: &str,
        params: &CompletionParams,
    ) -> GenerationResult<String>;

    /// Generate a completion with a per-token streaming callback. The
    /// callback receives each new token ID and returns `false` to stop
    /// early. Returns the full generated text.
    fn complete_stream(
        &mut self,
        prompt: &str,
        params: &CompletionParams,
        callback: &mut dyn FnMut(u32) -> bool,
    ) -> GenerationResult<String>;

    /// Generate a chat-turn completion. The implementation applies the
    /// model's chat template internally and returns only the assistant's
    /// new response (the prompt is stripped). Callback receives each new
    /// token ID and returns `false` to stop early.
    fn complete_turn_stream(
        &mut self,
        messages: &[(&str, &str)],
        params: &CompletionParams,
        callback: &mut dyn FnMut(u32) -> bool,
    ) -> GenerationResult<String>;

    /// Generate a multimodal chat-turn completion with image/video frame byte buffers.
    ///
    /// When `images` is empty, defaults to [`Self::complete_turn_stream`].
    /// Text-only backends return an error when `images` is non-empty.
    fn complete_turn_multimodal_stream(
        &mut self,
        messages: &[(&str, &str)],
        images: &[Vec<u8>],
        params: &CompletionParams,
        callback: &mut dyn FnMut(u32) -> bool,
    ) -> GenerationResult<String> {
        if images.is_empty() {
            return self.complete_turn_stream(messages, params, callback);
        }
        let _ = (messages, params, callback);
        Err(GenerationError::Generation(
            "multimodal input is not supported by this backend/model".into(),
        ))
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
