use microinfer_serve_api::{BackendSpec, LlmServeBuilder, LlmServeSvc};

use super::super::builder::SpiLlmServeBuilder;

/// SPI [`LlmServeSvc`] implementation.
pub struct SpiLlmServeSvc;

impl LlmServeSvc for SpiLlmServeSvc {
    fn builder<S: BackendSpec>(spec: S) -> impl LlmServeBuilder<BackendSpec = S> {
        SpiLlmServeBuilder::from(spec)
    }
}
