use std::sync::Arc;
use std::time::Duration;

use microinfer_generation_handler::GeneratorHandler;
use microinfer_model_spi::{ModelSourceKind, ModelSourceSpec, NativeRustModelLoader, SpiInferenceModel};
use microinfer_runtime_api::ServeError;
use microinfer_runtime_api::server::{
    InferenceServer, ServeInferenceServerRequest, ServeInferenceServerResponse,
};
use microinfer_thread_config_api::ThreadConfig;
use microinfer_thread_config_std::StdThreadConfig;
use microinfer_throttle_api::Throttle;
use microinfer_throttle_std::StdThrottle;

use crate::backend::{ModelBackend, ModelSource};
use crate::cli::InferCli;
use crate::vo::{AppState, LoadedConfig, RuntimeServer, ServeArgs};

/// SPI [`InferenceServer`] implementation.
pub struct SpiInferenceServer;

impl InferenceServer for SpiInferenceServer {
    fn serve(
        &self,
        req: ServeInferenceServerRequest,
    ) -> Result<ServeInferenceServerResponse, ServeError> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|e| ServeError::Backend(e.to_string()))?;

        rt.block_on(async move {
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
            let app_cfg = InferCli::apply_serve_overrides(app_cfg, &args)
                .map_err(|e| ServeError::Config(format!("override failed: {e}")))?;

            let profile = InferCli::parse_opt_profile(app_cfg.runtime().opt_profile())
                .map_err(|e| ServeError::Config(format!("opt_profile failed: {e}")))?;
            let _ = profile.apply();
            let _ = StdThreadConfig::default().apply();

            let merged_toml = LoadedConfig::load_merged_toml(&loader);
            let throttle: StdThrottle = InferCli::build_throttle(&app_cfg)
                .map_err(|e| ServeError::Config(format!("throttle failed: {e}")))?;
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
                    let src_spec = ModelSourceSpec::new(
                        match app_cfg.model().source() {
                            ModelSource::Safetensors => ModelSourceKind::Safetensors,
                            ModelSource::Gguf => ModelSourceKind::Gguf,
                        },
                        app_cfg.model().id(),
                        app_cfg.model().path(),
                    );
                    let loaded = NativeRustModelLoader::load(
                        &src_spec,
                        profile,
                        &merged_toml,
                    )
                    .map_err(|e| ServeError::Config(format!("model load failed: {e}")))?;
                    let prefix_cache = GeneratorHandler::open_prefix_cache(1);
                    let model = SpiInferenceModel::from((loaded, prefix_cache));
                    let state = Arc::new(AppState::new(
                        model,
                        throttle,
                        request_timeout,
                        app_cfg.generation().spec_ngram(),
                        app_cfg.generation().max_batch_size(),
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


