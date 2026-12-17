use serde::Serialize;

use super::completion_choice::CompletionChoice;
use super::usage::Usage;

#[derive(Debug, Serialize)]
pub struct CompletionResponse {
    id: String,
    object: &'static str,
    created: i64,
    model: String,
    choices: Vec<CompletionChoice>,
    usage: Usage,
}

impl CompletionResponse {
    pub fn new(
        id: String,
        object: &'static str,
        created: i64,
        model: String,
        choices: Vec<CompletionChoice>,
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


