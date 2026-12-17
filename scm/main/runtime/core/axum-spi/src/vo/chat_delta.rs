use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

impl ChatDelta {
    pub fn new(role: Option<String>, content: Option<String>) -> Self {
        Self { role, content }
    }
}


