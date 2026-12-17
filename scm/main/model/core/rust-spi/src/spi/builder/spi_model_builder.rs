use microinfer_model_api::{BuilderError, InferenceModel, ModelBuilder, ModelSvc};

use super::super::svc::SpiModelSvc;

/// SPI [`ModelBuilder`] implementation.
pub struct SpiModelBuilder<M: InferenceModel>(M);

impl<M: InferenceModel> From<M> for SpiModelBuilder<M> {
    fn from(model: M) -> Self {
        Self(model)
    }
}

impl<M: InferenceModel> ModelBuilder for SpiModelBuilder<M> {
    type InferenceModel = M;
    type WithInferenceModel<M2: InferenceModel> = SpiModelBuilder<M2>;

    fn with_inference_model<M2: InferenceModel>(self, model: M2) -> Self::WithInferenceModel<M2> {
        SpiModelBuilder(model)
    }

    fn build(self) -> Result<impl ModelSvc, BuilderError> {
        let _ = self.0;
        Ok(SpiModelSvc)
    }
}
