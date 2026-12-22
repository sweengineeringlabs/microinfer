use microinfer_model_api::{InferenceModel, ModelBuilder, ModelSvc};

use super::super::builder::SpiModelBuilder;

/// SPI [`ModelSvc`] implementation.
pub struct SpiModelSvc;

impl ModelSvc for SpiModelSvc {
    fn builder<M: InferenceModel + 'static>(model: M) -> impl ModelBuilder {
        SpiModelBuilder::from(model)
    }
}
