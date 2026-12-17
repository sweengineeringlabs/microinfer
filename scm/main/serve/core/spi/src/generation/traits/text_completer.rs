use crate::generation::error::{GenerationError, GenerationResult};
use crate::generation::vo::CompletionParams;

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
