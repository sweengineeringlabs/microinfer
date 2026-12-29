use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

use llmodel_model_api::OptProfile;
use microinfer_model_api::InferenceModel;
use microinfer_runtime_api::{
    InferenceServer, ServeError, ServeInferenceServerRequest, ServeInferenceServerResponse,
};
use microinfer_throttle_api::Throttle;
use synchronous_workload_pattern::executor::WorkloadExecutor;

use crate::vo::{
    AppConfig, AppState, LoadedConfig, ModelBackend, ModelSource, RuntimeServer, ServeArgs,
};

/// SPI [`InferenceServer`] implementation wired with injected dependencies.
pub struct SpiInferenceServer<M, T, W, FLoad, FThrottle, FThread> {
    load_model: FLoad,
    build_throttle: FThrottle,
    apply_threads: FThread,
    bench_executor: Option<W>,
    _marker: PhantomData<fn() -> (M, T)>,
}

impl<M, T, W, FLoad, FThrottle, FThread> From<(FLoad, FThrottle, FThread, Option<W>)>
    for SpiInferenceServer<M, T, W, FLoad, FThrottle, FThread>
{
    fn from(
        (load_model, build_throttle, apply_threads, bench_executor): (
            FLoad,
            FThrottle,
            FThread,
            Option<W>,
        ),
    ) -> Self {
        Self {
            load_model,
            build_throttle,
            apply_threads,
            bench_executor,
            _marker: PhantomData,
        }
    }
}

impl<M, T, W, FLoad, FThrottle, FThread> InferenceServer
    for SpiInferenceServer<M, T, W, FLoad, FThrottle, FThread>
where
    M: InferenceModel + 'static,
    T: Throttle + 'static,
    W: WorkloadExecutor + Clone + 'static,
    FLoad: Fn(ModelSource, Option<&str>, Option<&str>, OptProfile, &str) -> Result<M, ServeError>
        + Send
        + Sync,
    FThrottle: Fn(&AppConfig) -> Result<T, ServeError> + Send + Sync,
    FThread: Fn() + Send + Sync,
{
    fn serve(
        &self,
        req: ServeInferenceServerRequest,
    ) -> Result<ServeInferenceServerResponse, ServeError> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|e| ServeError::Backend(e.to_string()))?;

        rt.block_on(async {
            let loader = LoadedConfig::build_loader()
                .map_err(|e| ServeError::Config(format!("Config load failed: {e}")))?;
            let app_cfg = LoadedConfig::load_app_config(&loader)
                .map_err(|e| ServeError::Config(format!("Failed to load AppConfig: {e}")))?;
            let args = ServeArgs::new(
                req.model_override().map(str::to_string),
                None,
                req.host_override().map(str::to_string),
                req.port_override(),
                None,
                None,
            );
            let app_cfg = AppConfig::apply_serve_overrides(app_cfg, &args)
                .map_err(|e| ServeError::Config(format!("override failed: {e}")))?;

            let profile = AppConfig::parse_opt_profile(app_cfg.runtime().opt_profile())
                .map_err(|e| ServeError::Config(format!("opt_profile failed: {e}")))?;
            (self.apply_threads)();

            let merged_toml = LoadedConfig::load_merged_toml(&loader);
            let throttle = (self.build_throttle)(&app_cfg)?;
            let request_timeout = if app_cfg.generation().request_timeout_secs() == 0 {
                None
            } else {
                Some(Duration::from_secs(
                    app_cfg.generation().request_timeout_secs(),
                ))
            };
            let _cap = throttle.capacity();
            let bind = format!("{}:{}", app_cfg.server().host(), app_cfg.server().port());
            let model_id = app_cfg.model().id().unwrap_or("local").to_string();
            match app_cfg.model().backend() {
                ModelBackend::NativeRust => {
                    let model = (self.load_model)(
                        app_cfg.model().source(),
                        app_cfg.model().id(),
                        app_cfg.model().path(),
                        profile,
                        &merged_toml,
                    )?;
                    let state = Arc::new(AppState::new(
                        model,
                        throttle,
                        request_timeout,
                        app_cfg.generation().spec_ngram(),
                        app_cfg.generation().max_batch_size(),
                        self.bench_executor.clone(),
                    ));
                    RuntimeServer::run_server(state, bind)
                        .await
                        .map_err(|e| ServeError::Backend(e.to_string()))?;
                }
                other => {
                    return Err(ServeError::Config(format!(
                        "[model].backend = {:?} is not enabled",
                        other
                    )));
                }
            }
            Ok(ServeInferenceServerResponse::new(model_id))
        })
    }
}
