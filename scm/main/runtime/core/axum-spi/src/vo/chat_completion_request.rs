use serde::Deserialize;

use super::chat_message::ChatMessage;

/// OpenAI-compatible chat completion request.
#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default = "ChatCompletionRequest::default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "ChatCompletionRequest::default_temperature")]
    temperature: f32,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
}

impl ChatCompletionRequest {
    pub fn from_parts(
        model: String,
        messages: Vec<ChatMessage>,
        max_tokens: usize,
        temperature: f32,
        top_k: Option<usize>,
        top_p: Option<f32>,
        repetition_penalty: Option<f32>,
        stream: bool,
        tools: Option<Vec<serde_json::Value>>,
        tool_choice: Option<serde_json::Value>,
    ) -> Self {
        Self {
            model,
            messages,
            max_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            stream,
            tools,
            tool_choice,
        }
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    pub fn top_k(&self) -> Option<usize> {
        self.top_k
    }

    pub fn top_p(&self) -> Option<f32> {
        self.top_p
    }

    pub fn repetition_penalty(&self) -> Option<f32> {
        self.repetition_penalty
    }

    pub fn stream(&self) -> bool {
        self.stream
    }

    pub fn tools(&self) -> Option<&[serde_json::Value]> {
        self.tools.as_deref()
    }

    pub fn tool_choice(&self) -> Option<&serde_json::Value> {
        self.tool_choice.as_ref()
    }

    pub fn default_max_tokens() -> usize {
        4096
    }

    pub fn default_temperature() -> f32 {
        0.8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chat_completion_request_default_max_tokens() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(req.max_tokens(), 4096);
    }
}


