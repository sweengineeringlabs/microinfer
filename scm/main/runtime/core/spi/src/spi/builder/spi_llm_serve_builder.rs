use microinfer_model_api::InferenceModel;
use microinfer_runtime_api::backend::BackendSpec;
use microinfer_runtime_api::server::InferenceServer;
use microinfer_runtime_api::{BuilderError, LlmServeBuilder, LlmServeSvc};
use microinfer_thread_config_api::ThreadConfig;
use microinfer_throttle_api::Throttle;

use super::super::svc::SpiLlmServeSvc;

/// SPI [`LlmServeBuilder`] implementation.
pub struct SpiLlmServeBuilder<S: BackendSpec>(S);

impl<S: BackendSpec> From<S> for SpiLlmServeBuilder<S> {
    fn from(spec: S) -> Self {
        Self(spec)
    }
}

impl<S: BackendSpec> LlmServeBuilder for SpiLlmServeBuilder<S> {
    type BackendSpec = S;
    type WithBackendSpec<S2: BackendSpec> = SpiLlmServeBuilder<S2>;
    type WithThreadConfig<C: ThreadConfig> = SpiLlmServeBuilder<S>;
    type WithThrottle<T: Throttle> = SpiLlmServeBuilder<S>;
    type WithInferenceServer<I: InferenceServer> = SpiLlmServeBuilder<S>;
    type WithInferenceModel<M: InferenceModel> = SpiLlmServeBuilder<S>;

    fn with_backend_spec<S2: BackendSpec>(self, spec: S2) -> Self::WithBackendSpec<S2> {
        SpiLlmServeBuilder(spec)
    }

    fn with_thread_config<C: ThreadConfig>(self, _config: C) -> Self::WithThreadConfig<C> {
        self
    }

    fn with_throttle<T: Throttle>(self, _throttle: T) -> Self::WithThrottle<T> {
        self
    }

    fn with_inference_server<I: InferenceServer>(self, _server: I) -> Self::WithInferenceServer<I> {
        self
    }

    fn with_inference_model<M: InferenceModel>(self, _model: M) -> Self::WithInferenceModel<M> {
        self
    }

    fn build(self) -> Result<impl LlmServeSvc, BuilderError> {
        let _ = self.0;
        Ok(SpiLlmServeSvc)
    }
}


