use serde::Serialize;

use super::chat_choice::ChatChoice;
use super::usage::Usage;

/// OpenAI-compatible chat completion response.
#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: i64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
}

impl ChatCompletionResponse {
    pub fn new(
        id: String,
        object: &'static str,
        created: i64,
        model: String,
        choices: Vec<ChatChoice>,
        usage: Usage,
    ) -> Self {
        Self {
            id,
            object,
            created,
            model,
            choices,
            usage,
        }
    }
}


