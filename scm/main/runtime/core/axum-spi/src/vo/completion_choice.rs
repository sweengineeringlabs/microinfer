use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    index: usize,
    text: String,
    finish_reason: String,
}

impl CompletionChoice {
    pub fn new(index: usize, text: String, finish_reason: String) -> Self {
        Self {
            index,
            text,
            finish_reason,
        }
    }
}


