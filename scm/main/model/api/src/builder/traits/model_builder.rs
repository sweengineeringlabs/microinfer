use crate::builder::error::BuilderError;
use crate::traits::{InferenceModel, ModelSvc};

/// Builder contract for [`ModelSvc`].
///
/// ```compile_fail
/// use microinfer_model_api::ModelBuilder;
/// fn bad<B: ModelBuilder>(b: B) {
///     let _ = b.with_inference_model(42u32);
/// }
/// ```
pub trait ModelBuilder: Sized {
    /// Installed [`InferenceModel`] slot type.
    type InferenceModel: InferenceModel;
    /// Type-changing builder state after attaching an [`InferenceModel`].
    type WithInferenceModel<M: InferenceModel>: ModelBuilder<InferenceModel = M>;

    /// Attach an [`InferenceModel`] capability.
    fn with_inference_model<M: InferenceModel>(self, model: M) -> Self::WithInferenceModel<M>;

    /// Build and validate the assembled [`ModelSvc`].
    fn build(self) -> Result<impl ModelSvc, BuilderError>;
}
