use microinfer_model_api::{InferenceModel, ModelBuilder, ModelSvc};

use super::super::builder::SpiModelBuilder;

/// SPI [`ModelSvc`] implementation.
pub struct SpiModelSvc;

impl ModelSvc for SpiModelSvc {
    fn builder<M: InferenceModel>(model: M) -> impl ModelBuilder<InferenceModel = M> {
        SpiModelBuilder::from(model)
    }
}
