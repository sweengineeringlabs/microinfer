use serde::Serialize;

/// Health check response.
#[derive(Debug, Serialize)]
pub struct HealthResponse {
    status: String,
    model: Option<String>,
}

impl HealthResponse {
    pub fn new(status: String, model: Option<String>) -> Self {
        Self { status, model }
    }
}


