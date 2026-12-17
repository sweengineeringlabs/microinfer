use crate::vo::CompletionParams;
use std::sync::mpsc::Sender;

/// Request DTO for [`TextCompleter::complete_turn_stream`](crate::TextCompleter::complete_turn_stream).
#[derive(Debug)]
pub struct CompleteTurnStreamTextCompleterRequest<'a> {
    messages: &'a [(&'a str, &'a str)],
    params: &'a CompletionParams,
    token_tx: Sender<u32>,
}

impl<'a> CompleteTurnStreamTextCompleterRequest<'a> {
    pub fn new(
        messages: &'a [(&'a str, &'a str)],
        params: &'a CompletionParams,
        token_tx: Sender<u32>,
    ) -> Self {
        Self {
            messages,
            params,
            token_tx,
        }
    }

    pub fn messages(&self) -> &[(&str, &str)] {
        self.messages
    }

    pub fn params(&self) -> &CompletionParams {
        self.params
    }

    pub fn token_tx(&self) -> &Sender<u32> {
        &self.token_tx
    }
}
