use crate::backend::BackendSpec;
use crate::builder::error::BuilderError;
use crate::server::InferenceServer;
use crate::traits::LlmServeSvc;
use microinfer_model_api::InferenceModel;
use microinfer_thread_config_api::ThreadConfig;
use microinfer_throttle_api::Throttle;

/// Builder contract for `runtime` domain services.
///
/// ```compile_fail
/// use microinfer_runtime_api::LlmServeBuilder;
/// fn bad<B: LlmServeBuilder>(b: B) {
///     let _ = b.with_backend_spec(42u32);
/// }
/// ```
/// ```compile_fail
/// use microinfer_runtime_api::LlmServeBuilder;
/// fn bad<B: LlmServeBuilder>(b: B) {
///     let _ = b.with_thread_config(42u32);
/// }
/// ```
/// ```compile_fail
/// use microinfer_runtime_api::LlmServeBuilder;
/// fn bad<B: LlmServeBuilder>(b: B) {
///     let _ = b.with_throttle(42u32);
/// }
/// ```
/// ```compile_fail
/// use microinfer_runtime_api::LlmServeBuilder;
/// fn bad<B: LlmServeBuilder>(b: B) {
///     let _ = b.with_inference_server(42u32);
/// }
/// ```
/// ```compile_fail
/// use microinfer_runtime_api::LlmServeBuilder;
/// fn bad<B: LlmServeBuilder>(b: B) {
///     let _ = b.with_inference_model(42u32);
/// }
/// ```
pub trait LlmServeBuilder: Sized {
    /// Installed [`BackendSpec`] slot type.
    type BackendSpec: BackendSpec;
    /// Type-changing builder state after attaching a [`BackendSpec`].
    type WithBackendSpec<S: BackendSpec>: LlmServeBuilder<BackendSpec = S>;
    /// Type-changing builder state after attaching a [`ThreadConfig`].
    type WithThreadConfig<C: ThreadConfig>: LlmServeBuilder<BackendSpec = Self::BackendSpec>;
    /// Type-changing builder state after attaching a [`Throttle`].
    type WithThrottle<T: Throttle>: LlmServeBuilder<BackendSpec = Self::BackendSpec>;
    /// Type-changing builder state after attaching an [`InferenceServer`].
    type WithInferenceServer<I: InferenceServer>: LlmServeBuilder<BackendSpec = Self::BackendSpec>;
    /// Type-changing builder state after attaching an [`InferenceModel`].
    type WithInferenceModel<M: InferenceModel>: LlmServeBuilder<BackendSpec = Self::BackendSpec>;

    /// Attach a [`BackendSpec`] capability.
    fn with_backend_spec<S: BackendSpec>(self, spec: S) -> Self::WithBackendSpec<S>;

    /// Attach a [`ThreadConfig`] capability.
    fn with_thread_config<C: ThreadConfig>(self, config: C) -> Self::WithThreadConfig<C>;

    /// Attach a [`Throttle`] capability.
    fn with_throttle<T: Throttle>(self, throttle: T) -> Self::WithThrottle<T>;

    /// Attach an [`InferenceServer`] capability.
    fn with_inference_server<I: InferenceServer>(self, server: I) -> Self::WithInferenceServer<I>;

    /// Attach an [`InferenceModel`] capability.
    fn with_inference_model<M: InferenceModel>(self, model: M) -> Self::WithInferenceModel<M>;

    /// Build and validate the assembled [`LlmServeSvc`].
    fn build(self) -> Result<impl LlmServeSvc, BuilderError>;
}


