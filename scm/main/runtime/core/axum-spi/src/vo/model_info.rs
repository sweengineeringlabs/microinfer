use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    id: String,
    object: &'static str,
    owned_by: String,
}

impl ModelInfo {
    pub fn new(id: String, object: &'static str, owned_by: String) -> Self {
        Self {
            id,
            object,
            owned_by,
        }
    }
}


