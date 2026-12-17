use crate::builder::error::BuilderError;
use crate::traits::{BackendSpec, LlmServeSvc};

/// Builder contract for `llmserve` domain services.
///
/// ```compile_fail
/// use microinfer_serve_api::LlmServeBuilder;
/// fn bad<B: LlmServeBuilder>(b: B) {
///     let _ = b.with_backend_spec(42u32);
/// }
/// ```
pub trait LlmServeBuilder: Sized {
    /// Installed [`BackendSpec`] slot type.
    type BackendSpec: BackendSpec;
    /// Type-changing builder state after attaching a [`BackendSpec`].
    type WithBackendSpec<S: BackendSpec>: LlmServeBuilder<BackendSpec = S>;

    /// Attach a [`BackendSpec`] capability.
    fn with_backend_spec<S: BackendSpec>(self, spec: S) -> Self::WithBackendSpec<S>;

    /// Build and validate the assembled [`LlmServeSvc`].
    fn build(self) -> Result<impl LlmServeSvc, BuilderError>;
}
