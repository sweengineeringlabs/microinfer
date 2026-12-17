use microinfer_runtime_api::backend::BackendSpec;
use microinfer_runtime_api::{LlmServeBuilder, LlmServeSvc};

use super::super::builder::SpiLlmServeBuilder;

/// SPI [`LlmServeSvc`] implementation.
pub struct SpiLlmServeSvc;

impl LlmServeSvc for SpiLlmServeSvc {
    fn builder<S: BackendSpec>(spec: S) -> impl LlmServeBuilder<BackendSpec = S> {
        SpiLlmServeBuilder::from(spec)
    }
}


