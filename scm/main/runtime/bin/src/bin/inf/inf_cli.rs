use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};

#[global_allocator]
static GLOBAL_ALLOC: microinfer_runtime_spi::CountingAlloc = microinfer_runtime_spi::CountingAlloc;
use clap::{Args, Parser, Subcommand};
use hardware_pattern::{Hardware, HardwareBuilder, HardwareProfile, HardwareSvc};
use hardware_os_spi::SpiHardwareSvc;
use llmodel_model_api::{
    LoadModelModelEngineRequest, ModelEngine, ModelEngineBuilder, ModelEngineSvc, ModelSource,
    OptProfile, RegisterWorkloadModelEngineRequest,
};
use llmodel_model_llmtensor_spi::SpiModelEngineSvc;
use llmodel_model_handler::ModelEngineHandler;
use llmtensor_quantization_api::{QuantKernelBuilder, QuantKernelSvc};
use llmtensor_quantization_math2lm_spi::SpiQuantKernelSvc;
use microinfer_generation_spi::SpiTextCompleter;
use microinfer_model_api::{InferenceModel, ModelIdInferenceModelRequest};
use microinfer_model_spi::SpiInferenceModel;
use microinfer_prefix_cache_spi::SpiPrefixCache;
use microinfer_runtime_spi::{
    AppConfig, AppState, LoadReport, LoadedConfig, ModelBackend, ModelSource as RuntimeModelSource,
    RuntimeServer, ServeArgs, SpiPolicyResolver, SpiWorkloadExecutor,
};
use microinfer_thread_config_handler::ThreadConfigHandler;
use microinfer_thread_config_spi::{SpiThreadConfig, SpiThreadConfigSvc};
use microinfer_throttle_api::Throttle;
use microinfer_throttle_spi::SpiThrottle;
use swe_cli::{VerbosityArgs, install_panic_hook};
use synchronous_workload_pattern::executor::WorkloadExecutor;
use synchronous_workload_pattern::{
    BenchPolicy, ExecutionPolicy, WastePolicy, WorkloadExecutorBuilder, WorkloadExecutorSvc,
};
use synchronous_workload_std::StdWorkloadExecutorSvc;

#[derive(Args, Debug, Default, Clone)]
struct ServeCliArgs {
    /// Override model GGUF path (`.gguf`) or HuggingFace repo ID from config.
    #[arg(long, value_name = "PATH_OR_ID")]
    model: Option<String>,

    /// Override inference backend (`native_rust` or `llama_cpp`).
    #[arg(long, value_name = "BACKEND")]
    backend: Option<String>,

    /// Override server bind host (e.g. `127.0.0.1` or `0.0.0.0`).
    #[arg(long)]
    host: Option<String>,

    /// Override server listen port (e.g. `8080` or `8081`).
    #[arg(long)]
    port: Option<u16>,

    /// Override maximum concurrent inference requests.
    #[arg(long)]
    max_concurrent: Option<usize>,

    /// Workload-engine benchmarking mode (`disabled`, `collect`, `log:<N>`).
    #[arg(long, value_name = "MODE")]
    bench_workload: Option<String>,
}

impl From<ServeCliArgs> for ServeArgs {
    fn from(a: ServeCliArgs) -> Self {
        ServeArgs::new(
            a.model,
            a.backend,
            a.host,
            a.port,
            a.max_concurrent,
            a.bench_workload,
        )
    }
}

#[derive(Parser)]
#[command(
    name = "inf",
    version,
    about = "Microinfer HTTP daemon — OpenAI-compatible /v1/chat/completions + /v1/embeddings",
    long_about = "Microinfer HTTP daemon serving OpenAI-compatible /v1/chat/completions, /v1/completions, /v1/embeddings, and /v1/models.\nReads defaults from ~/.config/llminference/application.toml (or XDG_CONFIG_HOME) with optional CLI overrides on `inf serve`.",
    after_help = "Examples:\n  inf serve\n  inf serve --model ~/models/qwen4-35b-a3b-q4_k_m.gguf --port 8081\n  inf bench --url http://127.0.0.1:8080",
)]
struct Cli {
    #[command(flatten)]
    verbosity: VerbosityArgs,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Start the inference HTTP daemon (config defaults with optional CLI overrides).
    Serve(ServeCliArgs),

    /// Profile the running infer server to derive a safe max_concurrent threshold.
    Bench {
        /// Base URL of the running infer server.
        #[arg(long, default_value = "http://127.0.0.1:8090")]
        url: String,
    },
}

/// Entry-point dispatcher for the `inf` inference daemon binary.
pub struct InfCli;

impl InfCli {
    fn probe_hardware<H: HardwareSvc + hardware_pattern::topology::TopologyProber + Default>()
    -> Result<HardwareProfile> {
        H::builder(H::default())
            .build()
            .probe_profile()
            .context("failed to probe host hardware profile")
    }

    fn assemble_engine<W: WorkloadExecutor + Clone + 'static>(exec: W) -> impl ModelEngine {
        let kernel = SpiQuantKernelSvc::builder(exec).build();
        SpiModelEngineSvc::builder(kernel).build()
    }

    fn assemble_executor(policy: ExecutionPolicy) -> impl WorkloadExecutor {
        StdWorkloadExecutorSvc::builder(
            StdWorkloadExecutorSvc::default(),
            StdWorkloadExecutorSvc::default(),
            StdWorkloadExecutorSvc::default(),
            StdWorkloadExecutorSvc::default(),
        )
        .with_policy_resolver(SpiPolicyResolver::from(policy))
        .build()
    }

    fn parse_bench_policy(raw: &str) -> Result<BenchPolicy> {
        let val = raw.trim().to_ascii_lowercase();
        if val.is_empty() || val == "disabled" || val == "off" || val == "false" {
            return Ok(BenchPolicy::Disabled);
        }
        if val == "collect" || val == "on" || val == "true" {
            return Ok(BenchPolicy::Collect);
        }
        if val == "log" {
            return Ok(BenchPolicy::LogAndCollect { every_n: 500 });
        }
        if let Some(n_str) = val.strip_prefix("log:") {
            let every_n: usize = n_str
                .parse()
                .with_context(|| format!("invalid --bench-workload log interval '{n_str}'"))?;
            return Ok(BenchPolicy::LogAndCollect {
                every_n: every_n.max(1),
            });
        }
        bail!("unsupported --bench-workload mode '{raw}' (expected disabled, collect, or log:<N>)")
    }

    fn resolve_bench_policy(bench_env: Option<&str>) -> Result<BenchPolicy> {
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if arg == "--bench-workload" {
                if let Some(val) = args.next() {
                    return Self::parse_bench_policy(&val);
                }
            } else if let Some(val) = arg.strip_prefix("--bench-workload=") {
                return Self::parse_bench_policy(val);
            }
        }
        if let Some(val) = bench_env {
            return Self::parse_bench_policy(val);
        }
        Ok(BenchPolicy::Disabled)
    }

    fn init_runtime(
        bench_env: Option<String>,
        lora_specs: Option<String>,
    ) -> Result<(BenchPolicy, Option<llmlora_multilora_spi::MultiLoraProvider>)> {
        let profile = Self::probe_hardware::<SpiHardwareSvc>()?;
        let bench_policy = Self::resolve_bench_policy(bench_env.as_deref())?;
        microinfer_runtime_spi::CountingAlloc::configure_tracking(bench_policy != BenchPolicy::Disabled);

        let lora_provider = if let Some(specs) = lora_specs {
            let tier_name = match profile.simd_tier().tier() {
                "Avx512" => "Avx2FmaF16c",
                other => other,
            };
            let lora_simd = infer_hardware_api::SimdTier::try_new(tier_name.to_string())
                .map_err(|e| anyhow::anyhow!("invalid lora simd tier: {e}"))?;
            let lora_profile = infer_hardware_api::HardwareProfile::try_new(
                profile.physical_cores(),
                profile.logical_cores(),
                profile.numa_nodes(),
                profile.l1d_bytes(),
                profile.l2_bytes(),
                profile.l3_bytes(),
                profile.cache_line_bytes(),
                lora_simd,
                profile.huge_pages_supported(),
                profile.bw_saturated_threads(),
                profile.spin_iters(),
                profile.barrier_cost_ns(),
            )
            .map_err(|e| anyhow::anyhow!("invalid lora hardware profile: {e}"))?;
            let mut provider = llmlora_multilora_spi::MultiLoraProvider::new(&lora_profile);
            for entry in specs.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some((id, path)) = entry.split_once('=') {
                    let adapter = llmlora_lib::load_peft_adapter_dir(
                        std::path::Path::new(path.trim()),
                        id.trim(),
                    )
                    .with_context(|| format!("failed to load LoRA adapter '{id}' from '{path}'"))?;
                    provider.register_adapter(adapter);
                }
            }
            Some(provider)
        } else {
            None
        };

        Ok((bench_policy, lora_provider))
    }

    /// Run the `inf` inference daemon CLI.
    pub fn run() -> Result<()> {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .try_init();
        install_panic_hook();

        let bench_env = std::env::var("MICROINFER_BENCH_WORKLOAD").ok();
        let lora_specs = std::env::var("MICROINFER_LORA").ok();
        let (bench_policy, lora_provider) = Self::init_runtime(bench_env, lora_specs)?;
        let exec_policy = ExecutionPolicy::try_new(4, 3, 1, 4, WastePolicy::Ignore, bench_policy)
            .map_err(|e| anyhow::anyhow!("invalid execution policy: {e}"))?;
        let shared_exec = SpiWorkloadExecutor::from(Arc::new(
            Self::assemble_executor(exec_policy),
        ));

        let cli = <Cli as Parser>::parse();
        match cli.command {
            Command::Serve(args) => Self::run_serve(cli.verbosity, args.into(), shared_exec, lora_provider),
            Command::Bench { url } => Self::run_bench(url),
        }
    }

    #[tokio::main(flavor = "multi_thread")]
    async fn run_serve<W: WorkloadExecutor + Clone + 'static>(
        verbosity: VerbosityArgs,
        args: ServeArgs,
        shared_exec: W,
        lora_provider: Option<llmlora_multilora_spi::MultiLoraProvider>,
    ) -> Result<()> {
        let loader = LoadedConfig::build_loader()
            .map_err(|e| anyhow::anyhow!("Config load failed: {}", e))?;
        let app_cfg = LoadedConfig::load_app_config(&loader)
            .map_err(|e| anyhow::anyhow!("Failed to load AppConfig: {}", e))?;
        let app_cfg = AppConfig::apply_serve_overrides(app_cfg, &args)?;

        let level = verbosity.resolve(app_cfg.logging().level());
        swe_cli::apply_logging_filter(&level);
        swe_cli::init_env_logger();

        let profile = AppConfig::parse_opt_profile(app_cfg.runtime().opt_profile())?;
        let threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let _ = ThreadConfigHandler::apply::<SpiThreadConfigSvc, _>(SpiThreadConfig::from(threads));

        let merged_toml = LoadedConfig::load_merged_toml(&loader);
        let throttle = match app_cfg.throttle().provider() {
            "semaphore" => SpiThrottle::from(app_cfg.throttle().semaphore().max_concurrent()),
            other => bail!(
                "Unknown [throttle].provider '{}' (expected: semaphore)",
                other
            ),
        };
        let request_timeout = if app_cfg.generation().request_timeout_secs() == 0 {
            None
        } else {
            Some(Duration::from_secs(
                app_cfg.generation().request_timeout_secs(),
            ))
        };

        match app_cfg.model().backend() {
            ModelBackend::NativeRust => {
                tracing::info!("Model backend: native_rust");
                let model = Self::load_native_model(
                    app_cfg.model().source(),
                    app_cfg.model().id(),
                    app_cfg.model().path(),
                    profile,
                    &merged_toml,
                    shared_exec.clone(),
                    lora_provider,
                )?;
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
                    Some(shared_exec),
                ));
                let bind = format!("{}:{}", app_cfg.server().host(), app_cfg.server().port());
                tracing::info!("infer: serving model '{}' on http://{}", model_id, bind);
                RuntimeServer::run_server(state, bind)
                    .await
                    .map_err(|e| anyhow::anyhow!("server error: {}", e))
            }
            other => bail!(
                "[model].backend = {:?} is not registered — rebuild with the \
                 appropriate feature flag (e.g. --features backend-llama-cpp)",
                other
            ),
        }
    }

    fn load_native_model<W: WorkloadExecutor + Clone + 'static>(
        source: RuntimeModelSource,
        id: Option<&str>,
        path: Option<&str>,
        profile: OptProfile,
        merged_toml: &str,
        workload: W,
        lora_provider: Option<llmlora_multilora_spi::MultiLoraProvider>,
    ) -> Result<impl InferenceModel + use<W>> {
        let model_source = match source {
            RuntimeModelSource::Safetensors => {
                let target = path.or(id).ok_or_else(|| {
                    anyhow::anyhow!(
                        "[model].source = \"safetensors\" requires [model].path or [model].id"
                    )
                })?;
                ModelSource::Safetensors {
                    target: target.to_string(),
                    quantization_toml: merged_toml.to_string(),
                }
            }
            RuntimeModelSource::Gguf => {
                let path_str = path.ok_or_else(|| {
                    anyhow::anyhow!("[model].source = \"gguf\" requires [model].path")
                })?;
                ModelSource::Gguf {
                    path: PathBuf::from(path_str),
                }
            }
        };
        let engine = Arc::new(Self::assemble_engine(workload.clone()));
        if let Some(provider) = lora_provider {
            ModelEngineHandler::register_lora(
                engine.as_ref(),
                llmodel_model_api::RegisterLoraModelEngineRequest::new(provider),
            )
            .map_err(|e| anyhow::anyhow!("failed to register LoRA provider: {e}"))?;
        }
        ModelEngineHandler::register_workload(
            engine.as_ref(),
            RegisterWorkloadModelEngineRequest::new(workload),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let loaded = engine
            .load_model(LoadModelModelEngineRequest::new(model_source, profile))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let summary = loaded.summary();
        let cache = SpiPrefixCache::from(1);
        let completer = SpiTextCompleter::from((
            Arc::clone(&engine),
            summary.vocab_size(),
            summary.max_seq_len(),
            profile,
            summary.eos_token_id(),
            summary.bos_token_id(),
            summary.chat_template().map(str::to_string),
            Some(cache),
        ));
        Ok(SpiInferenceModel::from((
            engine,
            summary.model_id().to_string(),
            completer,
        )))
    }

    #[tokio::main(flavor = "multi_thread")]
    async fn run_bench(url: String) -> Result<()> {
        tracing::info!("Profiling infer server at {} ...", url);
        println!("Profiling infer server at {} ...", url);
        println!("(server must be running: `inf serve`)");
        println!();
        let report = LoadReport::run_bench(&url).await?;
        println!(
            "total={} failed={} best_concurrency={} peak_rps={:.1} p99_ms={:.1}",
            report.total_requests(),
            report.failed_requests(),
            report.requests_active_max(),
            report.requests_per_sec_max(),
            report.latency_p99_ms_max()
        );
        println!("# Paste into application.toml:");
        println!("[throttle.semaphore]");
        println!("max_concurrent = {}", report.requests_active_max());
        Ok(())
    }
}
