use serde::{Deserialize, Serialize};

/// A single OpenAI-compatible multimodal content part.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: super::image_url_part::ImageUrlPart },
}


