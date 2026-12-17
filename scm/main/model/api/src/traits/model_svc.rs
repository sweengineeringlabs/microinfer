use crate::builder::ModelBuilder;
use crate::traits::InferenceModel;

/// Root service facade for `model`.
pub trait ModelSvc {
    /// Construct a builder starting from an [`InferenceModel`] implementation.
    fn builder<M: InferenceModel>(model: M) -> impl ModelBuilder<InferenceModel = M>;
}
