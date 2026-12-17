use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use clap::{Parser, Subcommand};

use configbuilder::SectionLoaderImpl;
use crate::{Model, ModelBackend, ModelBackendLoader, ModelSource, ModelSpec};
use crate::ThreadConfig;
use llmmodel_model::OptProfile;
use swe_cli::{Cli as SweCli, VerbosityArgs, install_panic_hook};

use super::app_config::AppConfig;
use super::bench::LoadReport;
use super::config_loader::LoadedConfig;
use super::native_rust_backend_loader::NativeRustBackendLoader;
use super::runtime_server::RuntimeServer;
use super::semaphore_throttle::SemaphoreThrottle;
use super::semaphore_throttle_spec::SemaphoreThrottleSpec;
use super::app_state::AppState;
use super::boxed_model::BoxedModel;
use super::serve_args::ServeArgs;
use super::server_config::ServerConfig;
use super::throttle_spec::ThrottleSpec;
use crate::traits::Throttle;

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
        install_panic_hook();
        let InferCli { verbosity, command } = self;
        match command {
            Command::Serve(args) => Self::run_serve(verbosity, args),
            Command::Bench { url } => Self::run_bench(url),
        }
    }
}

type BackendRegistry = HashMap<ModelBackend, Box<dyn ModelBackendLoader>>;

impl InferCli {
    #[tokio::main(flavor = "multi_thread")]
    pub async fn run_serve(verbosity: VerbosityArgs, args: ServeArgs) -> Result<()> {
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

        let thread_cfg = crate::AutoThreadConfig::new();
        if let Err(e) = thread_cfg.apply() {
            tracing::debug!("thread_cfg.apply(): {}", e);
        }

        let registry = Self::build_backend_registry();
        let model = Self::load_model(&registry, &app_cfg, profile, &loader)?;
        let model_id = model.model_id().to_string();
        let throttle = Self::build_throttle(&app_cfg)?;

        let request_timeout = if app_cfg.generation().request_timeout_secs() == 0 {
            None
        } else {
            Some(Duration::from_secs(app_cfg.generation().request_timeout_secs()))
        };

        tracing::info!(
            "infer: model='{}', max_concurrent={}, request_timeout={}",
            model_id,
            throttle.capacity(),
            request_timeout
                .map(|d| format!("{}s", d.as_secs()))
                .unwrap_or_else(|| "disabled".into())
        );

        let state = Arc::new(AppState::new(
            BoxedModel::new(model),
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

    pub fn build_backend_registry() -> BackendRegistry {
        let mut reg: BackendRegistry = HashMap::new();
        reg.insert(ModelBackend::NativeRust, Box::new(NativeRustBackendLoader));

        #[cfg(feature = "backend-llama-cpp")]
        reg.insert(
            ModelBackend::LlamaCpp,
            Box::new(microinfer_serve_spi::LlamaCppBackendLoader::default()),
        );

        reg
    }

    pub fn load_model(
        registry: &BackendRegistry,
        cfg: &AppConfig,
        profile: OptProfile,
        section_loader: &SectionLoaderImpl,
    ) -> Result<Box<dyn Model>> {
        let loader = registry.get(&cfg.model().backend()).ok_or_else(|| {
            anyhow!(
                "[model].backend = {:?} is not registered — rebuild with the \
                 appropriate feature flag (e.g. --features backend-llama-cpp)",
                cfg.model().backend()
            )
        })?;
        let merged_toml = LoadedConfig::load_merged_toml(section_loader);
        tracing::info!("Model backend: {}", loader.name());
        loader.load(cfg.model(), profile, &merged_toml)
    }

    pub fn build_throttle(cfg: &AppConfig) -> Result<SemaphoreThrottle> {
        match cfg.throttle().provider() {
            "semaphore" => Ok(SemaphoreThrottle::new(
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
        crate::spi::SharedWorkloadEngine::register_global(engine);
    }
}
