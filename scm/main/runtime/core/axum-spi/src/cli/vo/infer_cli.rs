use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};

use crate::backend::{ModelBackend, ModelSource, ModelSpec};
use microinfer_model_api::{InferenceModel, ModelIdInferenceModelRequest};
use llmodel_model_api::OptProfile;
use swe_cli::{Cli as SweCli, VerbosityArgs, install_panic_hook};

use crate::vo::{
    AppConfig, AppState, BenchReportHook, BenchResetHook, LoadReport, LoadedConfig, RuntimeServer,
    SemaphoreThrottleSpec, ServeArgs, ServerConfig, ThrottleSpec,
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
        bail!("InferCli must be launched via RuntimeHandler")
    }
}

impl InferCli {
    /// Parse CLI arguments and dispatch with dependencies injected by the handler.
    pub fn run_with<M, T, FLoad, FThrottle, FThread>(
        load_model: FLoad,
        build_throttle: FThrottle,
        apply_threads: FThread,
    ) -> Result<()>
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
        FLoad: FnOnce(ModelSource, Option<&str>, Option<&str>, OptProfile, &str) -> Result<M>,
        FThrottle: FnOnce(&AppConfig) -> Result<T>,
        FThread: FnOnce(),
    {
        Self::run_with_bench(load_model, build_throttle, apply_threads, None, None)
    }

    /// Parse CLI arguments and dispatch with dependencies and live `workload-engine` bench hooks.
    pub fn run_with_bench<M, T, FLoad, FThrottle, FThread>(
        load_model: FLoad,
        build_throttle: FThrottle,
        apply_threads: FThread,
        bench_report: Option<BenchReportHook>,
        bench_reset: Option<BenchResetHook>,
    ) -> Result<()>
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
        FLoad: FnOnce(ModelSource, Option<&str>, Option<&str>, OptProfile, &str) -> Result<M>,
        FThrottle: FnOnce(&AppConfig) -> Result<T>,
        FThread: FnOnce(),
    {
        let cli = <Self as Parser>::parse();
        cli.dispatch_with_bench(load_model, build_throttle, apply_threads, bench_report, bench_reset)
    }

    /// Dispatch CLI with dependencies injected by the handler.
    pub fn dispatch_with<M, T, FLoad, FThrottle, FThread>(
        self,
        load_model: FLoad,
        build_throttle: FThrottle,
        apply_threads: FThread,
    ) -> Result<()>
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
        FLoad: FnOnce(ModelSource, Option<&str>, Option<&str>, OptProfile, &str) -> Result<M>,
        FThrottle: FnOnce(&AppConfig) -> Result<T>,
        FThread: FnOnce(),
    {
        self.dispatch_with_bench(load_model, build_throttle, apply_threads, None, None)
    }

    /// Dispatch CLI with dependencies and live `workload-engine` bench hooks.
    pub fn dispatch_with_bench<M, T, FLoad, FThrottle, FThread>(
        self,
        load_model: FLoad,
        build_throttle: FThrottle,
        apply_threads: FThread,
        bench_report: Option<BenchReportHook>,
        bench_reset: Option<BenchResetHook>,
    ) -> Result<()>
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
        FLoad: FnOnce(ModelSource, Option<&str>, Option<&str>, OptProfile, &str) -> Result<M>,
        FThrottle: FnOnce(&AppConfig) -> Result<T>,
        FThread: FnOnce(),
    {
        install_panic_hook();
        let InferCli { verbosity, command } = self;
        match command {
            Command::Serve(args) => Self::run_serve_with(
                verbosity,
                args,
                load_model,
                build_throttle,
                apply_threads,
                bench_report,
                bench_reset,
            ),
            Command::Bench { url } => Self::run_bench(url),
        }
    }

    #[tokio::main(flavor = "multi_thread")]
    pub async fn run_serve_with<M, T, FLoad, FThrottle, FThread>(
        verbosity: VerbosityArgs,
        args: ServeArgs,
        load_model: FLoad,
        build_throttle: FThrottle,
        apply_threads: FThread,
        bench_report: Option<BenchReportHook>,
        bench_reset: Option<BenchResetHook>,
    ) -> Result<()>
    where
        M: InferenceModel + 'static,
        T: Throttle + 'static,
        FLoad: FnOnce(ModelSource, Option<&str>, Option<&str>, OptProfile, &str) -> Result<M>,
        FThrottle: FnOnce(&AppConfig) -> Result<T>,
        FThread: FnOnce(),
    {
        let loader = LoadedConfig::build_loader()
            .map_err(|e| anyhow::anyhow!("Config load failed: {}", e))?;

        let app_cfg = LoadedConfig::load_app_config(&loader)
            .map_err(|e| anyhow::anyhow!("Failed to load AppConfig: {}", e))?;
        let app_cfg = Self::apply_serve_overrides(app_cfg, &args)?;

        let level = verbosity.resolve(app_cfg.logging().level());
        swe_cli::apply_logging_filter(&level);
        swe_cli::init_env_logger();

        let profile = Self::parse_opt_profile(app_cfg.runtime().opt_profile())?;

        apply_threads();

        let merged_toml = LoadedConfig::load_merged_toml(&loader);
        let throttle = build_throttle(&app_cfg)?;

        let request_timeout = if app_cfg.generation().request_timeout_secs() == 0 {
            None
        } else {
            Some(Duration::from_secs(app_cfg.generation().request_timeout_secs()))
        };

        match app_cfg.model().backend() {
            ModelBackend::NativeRust => {
                tracing::info!("Model backend: native_rust");
                let model = load_model(
                    app_cfg.model().source(),
                    app_cfg.model().id(),
                    app_cfg.model().path(),
                    profile,
                    &merged_toml,
                )?;
                Self::serve_loaded_model(model, &app_cfg, throttle, request_timeout, bench_report, bench_reset).await
            }
            other => bail!(
                "[model].backend = {:?} is not registered — rebuild with the \
                 appropriate feature flag (e.g. --features backend-llama-cpp)",
                other
            ),
        }
    }

    pub async fn serve_loaded_model<M: InferenceModel + 'static, T: Throttle + 'static>(
        model: M,
        app_cfg: &AppConfig,
        throttle: T,
        request_timeout: Option<Duration>,
        bench_report: Option<BenchReportHook>,
        bench_reset: Option<BenchResetHook>,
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

        let state = Arc::new(
            AppState::new(
                model,
                throttle,
                request_timeout,
                app_cfg.generation().spec_ngram(),
                app_cfg.generation().max_batch_size(),
            )
            .with_bench(bench_report, bench_reset),
        );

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
            "aggressive" => Ok(OptProfile::Optimized),
            other => bail!(
                "Unknown runtime.opt_profile '{}' (expected: optimized, baseline, aggressive)",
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
    /// Register the process-wide [`WorkloadExecutor`] implementation (retained for compatibility).
    pub fn register_workload_engine<
        T: synchronous_workload_pattern::WorkloadExecutor + 'static,
    >(
        _engine: T,
    ) {
    }
}


