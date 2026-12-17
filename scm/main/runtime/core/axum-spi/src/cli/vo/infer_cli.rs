use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};

use crate::backend::{ModelBackend, ModelSource, ModelSpec};
use microinfer_generation_spi::PrefixCacheSlot;
use microinfer_model_api::{InferenceModel, ModelIdInferenceModelRequest};
use microinfer_model_spi::{ModelSourceKind, ModelSourceSpec, NativeRustModelLoader, SpiInferenceModel};
use microinfer_thread_config_api::ThreadConfig;
use microinfer_thread_config_spi::SpiThreadConfig;
use llmmodel_model::OptProfile;
use swe_cli::{Cli as SweCli, VerbosityArgs, install_panic_hook};

use crate::vo::{
    AppConfig, AppState, LoadReport, LoadedConfig, RuntimeServer, SemaphoreThrottleSpec,
    ServeArgs, ServerConfig, ThrottleSpec,
};
use microinfer_throttle_api::Throttle;

/// `infer` — inference HTTP daemon CLI.
#[derive(Parser)]
#[command(
    name = "inf",
    version,
    about = "Microinfer HTTP daemon — OpenAI-compatible /v1/chat/completions + /v1/embeddings",
    long_about = "Microinfer HTTP daemon serving OpenAI-compatible /v1/chat/completions, /v1/completions, /v1/embeddings, and /v1/models.\nReads defaults from ~/.config/llminference/application.toml (or XDG_CONFIG_HOME) with optional CLI overrides on `inf serve`.",
    after_help = "Examples:\n  inf serve\n  inf serve --model ~/models/qwen4-35b-a3b-q4_k_m.gguf --port 8081\n  inf bench --url http://127.0.0.1:8080",
)]
pub struct InferCli {
    #[command(flatten)]
    verbosity: VerbosityArgs,

    #[command(subcommand)]
    command: Command,
}


#[derive(Subcommand)]
enum Command {
    /// Start the inference HTTP daemon (config defaults with optional CLI overrides).
    #[command(
        after_help = "Examples:\n  inf serve\n  inf serve --model ~/models/qwen4-35b-a3b-q4_k_m.gguf --port 8081\n  inf serve --backend llama_cpp --port 8081 --max-concurrent 2"
    )]
    Serve(ServeArgs),

    /// Profile the running infer server to derive a safe max_concurrent threshold.
    Bench {
        /// Base URL of the running infer server.
        #[arg(long, default_value = "http://127.0.0.1:8090")]
        url: String,
    },
}

impl SweCli for InferCli {
    fn dispatch(self) -> Result<()> {
        self.dispatch_with_prefix_cache(None)
    }
}

impl InferCli {
    /// Parse CLI arguments and dispatch with an injected [`PrefixCacheSlot`].
    pub fn run_with_prefix_cache(prefix_cache: PrefixCacheSlot) -> Result<()> {
        let cli = <Self as Parser>::parse();
        cli.dispatch_with_prefix_cache(Some(prefix_cache))
    }

    /// Dispatch CLI with an optional persistent [`PrefixCacheSlot`] injected by the handler.
    pub fn dispatch_with_prefix_cache(self, prefix_cache: Option<PrefixCacheSlot>) -> Result<()> {
        install_panic_hook();
        let InferCli { verbosity, command } = self;
        match command {
            Command::Serve(args) => Self::run_serve_with_prefix_cache(verbosity, args, prefix_cache),
            Command::Bench { url } => Self::run_bench(url),
        }
    }

    pub fn run_serve(verbosity: VerbosityArgs, args: ServeArgs) -> Result<()> {
        Self::run_serve_with_prefix_cache(verbosity, args, None)
    }

    #[tokio::main(flavor = "multi_thread")]
    pub async fn run_serve_with_prefix_cache(
        verbosity: VerbosityArgs,
        args: ServeArgs,
        prefix_cache: Option<PrefixCacheSlot>,
    ) -> Result<()> {
        let loader = LoadedConfig::build_loader()
            .map_err(|e| anyhow::anyhow!("Config load failed: {}", e))?;

        let app_cfg = LoadedConfig::load_app_config(&loader)
            .map_err(|e| anyhow::anyhow!("Failed to load AppConfig: {}", e))?;
        let app_cfg = Self::apply_serve_overrides(app_cfg, &args)?;

        let level = verbosity.resolve(app_cfg.logging().level());
        swe_cli::apply_logging_filter(&level);
        swe_cli::init_env_logger();

        let profile = Self::parse_opt_profile(app_cfg.runtime().opt_profile())?;
        if let Err(e) = profile.apply() {
            tracing::warn!("profile.apply() failed: {}", e);
        }

        let thread_cfg = SpiThreadConfig::default();
        if let Err(e) = thread_cfg.apply() {
            tracing::debug!("thread_cfg.apply(): {}", e);
        }

        let merged_toml = LoadedConfig::load_merged_toml(&loader);
        let throttle = Self::build_throttle(&app_cfg)?;

        let request_timeout = if app_cfg.generation().request_timeout_secs() == 0 {
            None
        } else {
            Some(Duration::from_secs(app_cfg.generation().request_timeout_secs()))
        };

        match app_cfg.model().backend() {
            ModelBackend::NativeRust => {
                tracing::info!("Model backend: native_rust");
                let src_spec = ModelSourceSpec::new(
                    match app_cfg.model().source() {
                        ModelSource::Safetensors => ModelSourceKind::Safetensors,
                        ModelSource::Gguf => ModelSourceKind::Gguf,
                    },
                    app_cfg.model().id(),
                    app_cfg.model().path(),
                );
                let loaded = NativeRustModelLoader::load(&src_spec, profile, &merged_toml)?;
                let model = match prefix_cache {
                    Some(slot) => SpiInferenceModel::from((loaded, slot)),
                    None => SpiInferenceModel::from(loaded),
                };
                Self::serve_loaded_model(model, &app_cfg, throttle, request_timeout).await
            }
            other => bail!(
                "[model].backend = {:?} is not registered — rebuild with the \
                 appropriate feature flag (e.g. --features backend-llama-cpp)",
                other
            ),
        }
    }

    pub async fn serve_loaded_model<M: InferenceModel + 'static>(
        model: M,
        app_cfg: &AppConfig,
        throttle: microinfer_throttle_spi::SpiThrottle,
        request_timeout: Option<Duration>,
    ) -> Result<()> {
        let model_id = model
            .model_id(ModelIdInferenceModelRequest::new())
            .map_err(|e| anyhow::anyhow!("model_id failed: {}", e))?
            .id()
            .to_string();

        tracing::info!(
            "infer: model='{}', max_concurrent={}, request_timeout={}",
            model_id,
            throttle.capacity(),
            request_timeout
                .map(|d| format!("{}s", d.as_secs()))
                .unwrap_or_else(|| "disabled".into())
        );

        let state = Arc::new(AppState::new(
            model,
            throttle,
            request_timeout,
            app_cfg.generation().spec_ngram(),
            app_cfg.generation().max_batch_size(),
        ));

        let bind = format!("{}:{}", app_cfg.server().host(), app_cfg.server().port());
        tracing::info!("infer: serving model '{}' on http://{}", model_id, bind);

        RuntimeServer::run_server(state, bind)
            .await
            .map_err(|e| anyhow::anyhow!("server error: {}", e))
    }

    pub fn parse_opt_profile(s: &str) -> Result<OptProfile> {
        match s {
            "optimized" => Ok(OptProfile::Optimized),
            "baseline" => Ok(OptProfile::Baseline),
            "aggressive" => Ok(OptProfile::Aggressive),
            other => bail!(
                "Unknown runtime.opt_profile '{}' (expected: optimized, baseline, aggressive)",
                other
            ),
        }
    }

    pub fn build_throttle(cfg: &AppConfig) -> Result<microinfer_throttle_spi::SpiThrottle> {
        match cfg.throttle().provider() {
            "semaphore" => Ok(microinfer_throttle_spi::SpiThrottle::from(
                cfg.throttle().semaphore().max_concurrent(),
            )),
            other => bail!(
                "Unknown [throttle].provider '{}' (expected: semaphore)",
                other
            ),
        }
    }

    #[tokio::main(flavor = "multi_thread")]
    pub async fn run_bench(url: String) -> Result<()> {
        tracing::info!("Profiling infer server at {} ...", url);
        println!("Profiling infer server at {} ...", url);
        println!("(server must be running: `inf serve`)");
        println!();
        let report = LoadReport::run_bench(&url).await?;
        LoadReport::print_report(&report);
        Ok(())
    }

    pub fn apply_serve_overrides(cfg: AppConfig, args: &ServeArgs) -> Result<AppConfig> {
        let (server, mut model, runtime, throttle, generation, logging) = cfg.into_parts();
        let host = args
            .host()
            .map(str::to_string)
            .unwrap_or_else(|| server.host().to_string());
        let port = args.port().unwrap_or_else(|| server.port());
        let server = ServerConfig::new(host, port);

        let max_concurrent = args
            .max_concurrent()
            .unwrap_or_else(|| throttle.semaphore().max_concurrent());
        let throttle = ThrottleSpec::new(
            throttle.provider().to_string(),
            SemaphoreThrottleSpec::new(max_concurrent),
        );

        if args.backend().is_some() || args.model().is_some() {
            let backend = match args.backend() {
                Some("native_rust") => ModelBackend::NativeRust,
                Some("llama_cpp") | Some("llama.cpp") => ModelBackend::LlamaCpp,
                Some(other) => bail!(
                    "Unknown --backend '{}' (expected: native_rust, llama_cpp)",
                    other
                ),
                None => model.backend(),
            };
            let (source, id, path) = if let Some(m) = args.model() {
                if m.to_ascii_lowercase().ends_with(".gguf") {
                    (ModelSource::Gguf, model.id().map(str::to_string), Some(m.to_string()))
                } else {
                    (ModelSource::Safetensors, Some(m.to_string()), None)
                }
            } else {
                (
                    model.source(),
                    model.id().map(str::to_string),
                    model.path().map(str::to_string),
                )
            };
            model = ModelSpec::new(
                backend,
                source,
                id,
                path,
                model.mmproj_path().map(str::to_string),
            );
        }
        Ok(AppConfig::new(
            server,
            model,
            runtime,
            throttle,
            generation,
            logging,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_parses_serve_overrides() {
        let cli = InferCli::try_parse_from([
            "inf",
            "serve",
            "--model",
            "/tmp/qwen4.gguf",
            "--port",
            "8081",
            "--backend",
            "native_rust",
            "--max-concurrent",
            "2",
        ])
        .unwrap();
        match cli.command {
            Command::Serve(args) => {
                let cfg = InferCli::apply_serve_overrides(AppConfig::default(), &args).unwrap();
                assert_eq!(cfg.server().port(), 8081);
                assert_eq!(cfg.throttle().semaphore().max_concurrent(), 2);
                assert_eq!(cfg.model().backend(), ModelBackend::NativeRust);
                assert_eq!(cfg.model().source(), ModelSource::Gguf);
                assert_eq!(cfg.model().path(), Some("/tmp/qwen4.gguf"));
            }
            _ => panic!("expected serve subcommand"),
        }
    }

    #[test]
    fn test_apply_serve_overrides_rejects_unknown_backend() {
        let args = ServeArgs::new(None, Some("bogus".into()), None, None, None, None);
        assert!(InferCli::apply_serve_overrides(AppConfig::default(), &args).is_err());
    }
}

impl InferCli {
    /// Register a shared [infer_workload_engine_api::WorkloadEngine] globally for kernel and tensor ops.
    pub fn register_workload_engine<T: infer_workload_engine_api::WorkloadEngine + 'static>(engine: T) {
        let shared = Arc::new(engine);
        llmmodel_kernel::register_workload_engine(crate::spi::SharedWorkloadEngine::from(
            Arc::clone(&shared),
        ));
        swe_ml_tensor::register_workload_engine(crate::spi::SharedWorkloadEngine::from(shared));
    }
}


