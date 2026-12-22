use microinfer_model_api::{InferenceModel, ModelBuilder};

/// SPI [`ModelBuilder`] implementation.
pub struct SpiModelBuilder<M: InferenceModel>(M);

impl<M: InferenceModel> From<M> for SpiModelBuilder<M> {
    fn from(model: M) -> Self {
        Self(model)
    }
}

impl<M: InferenceModel> ModelBuilder for SpiModelBuilder<M> {
    fn build(self) -> impl InferenceModel {
        self.0
    }
}
