use crate::vo::CompletionParams;
use std::sync::mpsc::Sender;

/// Request DTO for [`TextCompleter::complete_turn_multimodal_stream`](crate::TextCompleter::complete_turn_multimodal_stream).
#[derive(Debug)]
pub struct CompleteTurnMultimodalStreamTextCompleterRequest<'a> {
    messages: &'a [(&'a str, &'a str)],
    images: &'a [Vec<u8>],
    params: &'a CompletionParams,
    token_tx: Sender<u32>,
}

impl<'a> CompleteTurnMultimodalStreamTextCompleterRequest<'a> {
    pub fn new(
        messages: &'a [(&'a str, &'a str)],
        images: &'a [Vec<u8>],
        params: &'a CompletionParams,
        token_tx: Sender<u32>,
    ) -> Self {
        Self {
            messages,
            images,
            params,
            token_tx,
        }
    }

    pub fn messages(&self) -> &[(&str, &str)] {
        self.messages
    }

    pub fn images(&self) -> &[Vec<u8>] {
        self.images
    }

    pub fn params(&self) -> &CompletionParams {
        self.params
    }

    pub fn token_tx(&self) -> &Sender<u32> {
        &self.token_tx
    }
}
