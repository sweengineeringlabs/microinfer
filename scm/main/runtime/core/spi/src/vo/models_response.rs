use serde::Serialize;

use super::model_info::ModelInfo;

/// Response for GET /v1/models.
#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelInfo>,
}

impl ModelsResponse {
    pub fn new(object: &'static str, data: Vec<ModelInfo>) -> Self {
        Self { object, data }
    }
}


