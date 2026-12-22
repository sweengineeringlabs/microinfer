use microinfer_runtime_api::{InferenceServer, LlmServeBuilder};

/// SPI [`LlmServeBuilder`] implementation.
pub struct SpiLlmServeBuilder<I: InferenceServer>(I);

impl<I: InferenceServer> From<I> for SpiLlmServeBuilder<I> {
    fn from(server: I) -> Self {
        Self(server)
    }
}

impl<I: InferenceServer> LlmServeBuilder for SpiLlmServeBuilder<I> {
    fn build(self) -> impl InferenceServer {
        self.0
    }
}
