use crate::traits::InferenceModel;

/// Builder contract for [`InferenceModel`].
pub trait ModelBuilder: Sized {
    /// Build the assembled [`InferenceModel`].
    fn build(self) -> impl InferenceModel;
}
