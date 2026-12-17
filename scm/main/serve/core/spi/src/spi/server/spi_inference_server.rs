use std::sync::Arc;
use std::time::Duration;

use microinfer_serve_api::server::{
    InferenceServer, ServeInferenceServerRequest, ServeInferenceServerResponse, ServerError,
};
use microinfer_serve_api::thread_config::ThreadConfig;
use microinfer_serve_api::throttle::Throttle;

use super::super::{SpiThreadConfig, SpiThrottle};
use crate::cli::InferCli;
use crate::vo::{AppState, LoadedConfig, RuntimeServer, ServeArgs};

/// SPI [`InferenceServer`] implementation.
pub struct SpiInferenceServer;

impl InferenceServer for SpiInferenceServer {
    fn serve(
        &self,
        req: ServeInferenceServerRequest,
    ) -> Result<ServeInferenceServerResponse, ServerError> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|e| ServerError::Backend(Box::new(e)))?;

        rt.block_on(async move {
            let loader = LoadedConfig::build_loader()
                .map_err(|e| ServerError::Config(format!("Config load failed: {e}")))?;
            let app_cfg = LoadedConfig::load_app_config(&loader)
                .map_err(|e| ServerError::Config(format!("Failed to load AppConfig: {e}")))?;
            let args = ServeArgs::new(
                req.model_override().map(str::to_string),
                None,
                req.host_override().map(str::to_string),
                req.port_override(),
                None,
                None,
            );
            let app_cfg = InferCli::apply_serve_overrides(app_cfg, &args)
                .map_err(|e| ServerError::Config(format!("override failed: {e}")))?;

            let profile = InferCli::parse_opt_profile(app_cfg.runtime().opt_profile())
                .map_err(|e| ServerError::Config(format!("opt_profile failed: {e}")))?;
            let _ = profile.apply();
            let _ = SpiThreadConfig::default().apply();

            let model = InferCli::load_model(&app_cfg, profile, &loader)
                .map_err(|e| ServerError::Config(format!("model load failed: {e}")))?;
            let model_id = model.model_id().to_string();
            let throttle: SpiThrottle = InferCli::build_throttle(&app_cfg)
                .map_err(|e| ServerError::Config(format!("throttle failed: {e}")))?;
            let request_timeout = if app_cfg.generation().request_timeout_secs() == 0 {
                None
            } else {
                Some(Duration::from_secs(
                    app_cfg.generation().request_timeout_secs(),
                ))
            };
            let _cap = throttle.capacity();
            let state = Arc::new(AppState::new(
                model,
                throttle,
                request_timeout,
                app_cfg.generation().spec_ngram(),
                app_cfg.generation().max_batch_size(),
            ));
            let bind = format!("{}:{}", app_cfg.server().host(), app_cfg.server().port());
            RuntimeServer::run_server(state, bind)
                .await
                .map_err(|e| ServerError::Backend(Box::new(e)))?;
            Ok(ServeInferenceServerResponse::new(model_id))
        })
    }
}
