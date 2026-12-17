use serde::{Deserialize, Serialize};

/// `image_url` payload (`data:image/...;base64,...` or local `file://` path).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ImageUrlPart {
    url: String,
}

impl ImageUrlPart {
    pub fn url(&self) -> &str {
        &self.url
    }
}


