/// Response DTO for [`TextCompleter::complete`](crate::TextCompleter::complete).
///
/// ```compile_fail
/// use microinfer_generation_api::CompleteTextCompleterResponse;
/// let _ = CompleteTextCompleterResponse { text: String::new() };
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct CompleteTextCompleterResponse {
    text: String,
}

impl CompleteTextCompleterResponse {
    pub fn new(text: String) -> Self {
        Self { text }
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}
