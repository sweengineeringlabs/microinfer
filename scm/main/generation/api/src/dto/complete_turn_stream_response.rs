/// Response DTO for [`TextCompleter::complete_turn_stream`](crate::TextCompleter::complete_turn_stream).
///
/// ```compile_fail
/// use microinfer_generation_api::CompleteTurnStreamTextCompleterResponse;
/// let _ = CompleteTurnStreamTextCompleterResponse { text: String::new() };
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct CompleteTurnStreamTextCompleterResponse {
    text: String,
}

impl CompleteTurnStreamTextCompleterResponse {
    pub fn new(text: String) -> Self {
        Self { text }
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}
