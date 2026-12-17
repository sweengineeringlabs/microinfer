/// Response DTO for [`TextCompleter::complete_stream`](crate::TextCompleter::complete_stream).
///
/// ```compile_fail
/// use microinfer_generation_api::CompleteStreamTextCompleterResponse;
/// let _ = CompleteStreamTextCompleterResponse { text: String::new() };
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct CompleteStreamTextCompleterResponse {
    text: String,
}

impl CompleteStreamTextCompleterResponse {
    pub fn new(text: String) -> Self {
        Self { text }
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}
