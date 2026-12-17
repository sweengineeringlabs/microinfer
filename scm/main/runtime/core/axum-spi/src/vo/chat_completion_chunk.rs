use serde::Serialize;

use super::chat_chunk_choice::ChatChunkChoice;
use super::usage::Usage;

/// SSE streaming chunk (OpenAI-compatible delta format).
#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: i64,
    model: String,
    choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
}

impl ChatCompletionChunk {
    pub fn new(
        id: String,
        object: &'static str,
        created: i64,
        model: String,
        choices: Vec<ChatChunkChoice>,
        usage: Option<Usage>,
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


