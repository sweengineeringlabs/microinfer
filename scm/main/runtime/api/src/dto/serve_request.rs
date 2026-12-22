/// Request DTO for [`InferenceServer::serve`](crate::server::InferenceServer::serve).
#[derive(Debug)]
pub struct ServeInferenceServerRequest {
    model_override: Option<String>,
    host_override: Option<String>,
    port_override: Option<u16>,
}

impl ServeInferenceServerRequest {
    /// Construct a [`ServeInferenceServerRequest`].
    pub fn new(
        model_override: Option<String>,
        host_override: Option<String>,
        port_override: Option<u16>,
    ) -> Self {
        Self {
            model_override,
            host_override,
            port_override,
        }
    }

    pub fn model_override(&self) -> Option<&str> {
        self.model_override.as_deref()
    }

    pub fn host_override(&self) -> Option<&str> {
        self.host_override.as_deref()
    }

    pub fn port_override(&self) -> Option<u16> {
        self.port_override
    }
}
