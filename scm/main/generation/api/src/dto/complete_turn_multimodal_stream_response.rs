/// Response DTO for [`TextCompleter::complete_turn_multimodal_stream`](crate::TextCompleter::complete_turn_multimodal_stream).
///
/// ```compile_fail
/// use microinfer_generation_api::CompleteTurnMultimodalStreamTextCompleterResponse;
/// let _ = CompleteTurnMultimodalStreamTextCompleterResponse { text: String::new() };
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct CompleteTurnMultimodalStreamTextCompleterResponse {
    text: String,
}

impl CompleteTurnMultimodalStreamTextCompleterResponse {
    pub fn new(text: String) -> Self {
        Self { text }
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}
