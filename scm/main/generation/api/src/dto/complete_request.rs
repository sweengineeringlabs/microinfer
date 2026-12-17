use crate::vo::CompletionParams;

/// Request DTO for [`TextCompleter::complete`](crate::TextCompleter::complete).
#[derive(Debug, Clone, Copy)]
pub struct CompleteTextCompleterRequest<'a> {
    prompt: &'a str,
    params: &'a CompletionParams,
}

impl<'a> CompleteTextCompleterRequest<'a> {
    pub fn new(prompt: &'a str, params: &'a CompletionParams) -> Self {
        Self { prompt, params }
    }

    pub fn prompt(&self) -> &str {
        self.prompt
    }

    pub fn params(&self) -> &CompletionParams {
        self.params
    }
}
