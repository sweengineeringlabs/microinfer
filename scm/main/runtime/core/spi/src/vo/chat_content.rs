use serde::{Deserialize, Serialize};

use super::content_part::ContentPart;

/// Message content: either a plain string or an array of text / `image_url` parts.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ChatContent {
    Text(String),
    Parts(Vec<ContentPart>),
}


