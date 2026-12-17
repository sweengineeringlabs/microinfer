use crate::vo::CompletionParams;
use std::sync::mpsc::Sender;

/// Request DTO for [`TextCompleter::complete_stream`](crate::TextCompleter::complete_stream).
#[derive(Debug)]
pub struct CompleteStreamTextCompleterRequest<'a> {
    prompt: &'a str,
    params: &'a CompletionParams,
    token_tx: Sender<u32>,
}

impl<'a> CompleteStreamTextCompleterRequest<'a> {
    pub fn new(prompt: &'a str, params: &'a CompletionParams, token_tx: Sender<u32>) -> Self {
        Self {
            prompt,
            params,
            token_tx,
        }
    }

    pub fn prompt(&self) -> &str {
        self.prompt
    }

    pub fn params(&self) -> &CompletionParams {
        self.params
    }

    pub fn token_tx(&self) -> &Sender<u32> {
        &self.token_tx
    }
}
