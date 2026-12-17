use serde::{Deserialize, Serialize};

use super::chat_content::ChatContent;

/// A single chat message (supports plain string or OpenAI-style multimodal content parts).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Option<ChatContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

impl ChatMessage {
    pub fn new(
        role: String,
        content: Option<ChatContent>,
        tool_calls: Option<Vec<serde_json::Value>>,
        tool_call_id: Option<String>,
        name: Option<String>,
    ) -> Self {
        Self {
            role,
            content,
            tool_calls,
            tool_call_id,
            name,
        }
    }

    pub fn role(&self) -> &str {
        &self.role
    }

    pub fn content(&self) -> Option<&ChatContent> {
        self.content.as_ref()
    }

    pub fn tool_calls(&self) -> Option<&[serde_json::Value]> {
        self.tool_calls.as_deref()
    }

    pub fn tool_call_id(&self) -> Option<&str> {
        self.tool_call_id.as_deref()
    }

    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}


