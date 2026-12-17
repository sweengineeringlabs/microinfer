use serde::Serialize;

use super::chat_delta::ChatDelta;

#[derive(Debug, Serialize)]
pub struct ChatChunkChoice {
    index: usize,
    delta: ChatDelta,
    finish_reason: Option<String>,
}

impl ChatChunkChoice {
    pub fn new(index: usize, delta: ChatDelta, finish_reason: Option<String>) -> Self {
        Self {
            index,
            delta,
            finish_reason,
        }
    }
}


