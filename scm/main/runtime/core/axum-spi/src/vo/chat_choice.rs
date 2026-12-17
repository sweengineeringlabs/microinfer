use serde::Serialize;

use super::chat_message::ChatMessage;

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    index: usize,
    message: ChatMessage,
    finish_reason: String,
}

impl ChatChoice {
    pub fn new(index: usize, message: ChatMessage, finish_reason: String) -> Self {
        Self {
            index,
            message,
            finish_reason,
        }
    }
}


