use microinfer_runtime_api::{InferenceServer, LlmServeBuilder, LlmServeSvc};

use super::super::builder::SpiLlmServeBuilder;

/// SPI [`LlmServeSvc`] implementation.
pub struct SpiLlmServeSvc;

impl LlmServeSvc for SpiLlmServeSvc {
    fn builder<I: InferenceServer + 'static>(server: I) -> impl LlmServeBuilder {
        SpiLlmServeBuilder::from(server)
    }
}
