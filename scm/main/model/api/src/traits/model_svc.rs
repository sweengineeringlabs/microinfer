use crate::builder::ModelBuilder;
use crate::traits::InferenceModel;

/// Root service facade for `model`.
pub trait ModelSvc: Send + Sync {
    /// Construct a builder starting from an [`InferenceModel`] implementation.
    fn builder<M: InferenceModel + 'static>(model: M) -> impl ModelBuilder;
}
