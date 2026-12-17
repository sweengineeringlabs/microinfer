use crate::dto::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse,
};
use crate::error::GenerationError;

/// Produces text from a language model.
///
/// Implementors own their own decode state (KV cache, sampler, tokenizer
/// bindings) internally — none of those types cross the trait surface.
pub trait TextCompleter: Send + Sync {
    /// Generate a completion for a raw prompt. Returns the full generated
    /// text (without the prompt).
    fn complete(
        &self,
        req: CompleteTextCompleterRequest<'_>,
    ) -> Result<CompleteTextCompleterResponse, GenerationError>;

    /// Generate a completion with a per-token streaming channel.
    fn complete_stream(
        &self,
        req: CompleteStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteStreamTextCompleterResponse, GenerationError>;

    /// Generate a chat-turn completion.
    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteTurnStreamTextCompleterResponse, GenerationError>;

    /// Generate a multimodal chat-turn completion with image/video frame byte buffers.
    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamTextCompleterResponse, GenerationError>;
}
