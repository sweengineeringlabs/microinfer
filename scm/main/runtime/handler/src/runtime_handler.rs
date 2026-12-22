use std::sync::Arc;

use anyhow::{Context, bail};
use infer_hardware_api::{Hardware, HardwareBuilder, HardwareSvc};
use infer_hardware_spi::SpiHardwareSvc;
use synchronous_workload_pattern::policy::{
    PolicyError, PolicyResolver, ResolvePolicyResolverRequest, ResolvePolicyResolverResponse,
};
use synchronous_workload_pattern::{
    BenchPolicy, BenchReport, ExecuteChunksWorkloadExecutorRequest,
    ExecuteChunksWorkloadExecutorResponse, ExecutionPolicy, ForEachWorkloadExecutorRequest,
    ForEachWorkloadExecutorResponse, RunWorkloadExecutorRequest, RunWorkloadExecutorResponse,
    WastePolicy, WorkChunk, WorkloadExecutor, WorkloadExecutorBuilder, WorkloadExecutorError,
    WorkloadExecutorSvc,
};
use synchronous_workload_rayon_spi::SpiWorkloadExecutorSvc;

struct StaticPolicyResolver(ExecutionPolicy);

impl PolicyResolver for StaticPolicyResolver {
    fn resolve(
        &self,
        _req: ResolvePolicyResolverRequest,
    ) -> Result<ResolvePolicyResolverResponse, PolicyError> {
        Ok(ResolvePolicyResolverResponse::new(self.0))
    }
}

struct SharedArcExecutor<E>(Arc<E>);

impl<E: WorkloadExecutor> WorkloadExecutor for SharedArcExecutor<E> {
    fn run<R, F: FnOnce() -> R>(
        &self,
        req: RunWorkloadExecutorRequest,
        f: F,
    ) -> Result<RunWorkloadExecutorResponse<R>, WorkloadExecutorError> {
        self.0.run(req, f)
    }

    fn for_each<T: Send, F: Fn(&mut T) + Sync>(
        &self,
        req: ForEachWorkloadExecutorRequest,
        items: &mut [T],
        f: F,
    ) -> Result<ForEachWorkloadExecutorResponse, WorkloadExecutorError> {
        self.0.for_each(req, items, f)
    }

    fn execute_chunks<F: Fn(WorkChunk) + Sync>(
        &self,
        req: ExecuteChunksWorkloadExecutorRequest,
        f: F,
    ) -> Result<ExecuteChunksWorkloadExecutorResponse, WorkloadExecutorError> {
        self.0.execute_chunks(req, f)
    }

    fn bench_report(&self) -> Option<BenchReport> {
        self.0.bench_report()
    }

    fn reset_bench(&self) {
        self.0.reset_bench()
    }
}

/// Stateless startup handler that probes hardware, registers the workload engine,
/// and launches [`microinfer_runtime_spi::InferCli`].
#[derive(Debug, Default, Clone, Copy)]
pub struct RuntimeHandler;

impl RuntimeHandler {
    fn parse_bench_policy(raw: &str) -> anyhow::Result<BenchPolicy> {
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

    fn resolve_bench_policy(bench_env: Option<&str>) -> anyhow::Result<BenchPolicy> {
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

    /// Probe host hardware via [`SpiHardwareSvc`] and run the default `InferCli`.
    pub fn run() -> anyhow::Result<()> {
        Self::run_with_env(None, None)
    }

    /// Run the `inf` server entrypoint.
    pub fn run_inf() -> anyhow::Result<()> {
        let mut bench_env = std::env::var("MICROINFER_BENCH_WORKLOAD").ok();
        if bench_env.is_none() {
            let mut args = std::env::args().skip(1);
            while let Some(arg) = args.next() {
                if arg == "--bench-workload" {
                    bench_env = args.next();
                    break;
                } else if let Some(val) = arg.strip_prefix("--bench-workload=") {
                    bench_env = Some(val.to_string());
                    break;
                }
            }
        }
        let lora_specs = std::env::var("MICROINFER_LORA").ok();
        Self::run_with_env(bench_env, lora_specs)
    }

    /// Run the `mictl` CLI entrypoint.
    pub fn run_mictl() -> anyhow::Result<()> {
        Self::init_runtime(None, None)?;
        let cache = microinfer_prefix_cache_handler::PrefixCacheHandler::open_in_memory(1);
        microinfer_runtime_spi::Cli::run_with(
            || {
                use llmodel_model_api::{
                    ModelEngineBuilder, ModelEngineSvc, RegisterWorkloadModelEngineRequest,
                };
                use synchronous_workload_pattern::{WorkloadExecutorBuilder, WorkloadExecutorSvc};
                use synchronous_workload_rayon_spi::SpiWorkloadExecutorSvc;
                let engine = llmodel_model_cpu_spi::SpiModelEngineSvc::builder().build();
                let exec = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
                let _ = llmodel_model_handler::ModelEngineHandler::register_workload(
                    &engine,
                    RegisterWorkloadModelEngineRequest::new(exec),
                );
                engine
            },
            cache,
        )
    }

    /// Run default `InferCli` with environment configuration passed from the `bin` boundary.
    pub fn run_with_env(bench_env: Option<String>, lora_specs: Option<String>) -> anyhow::Result<()> {
        let bench_policy = Self::init_runtime(bench_env, lora_specs)?;
        let exec_policy = ExecutionPolicy::try_new(4, 3, 1, 4, WastePolicy::Ignore, bench_policy)
            .map_err(|e| anyhow::anyhow!("invalid execution policy: {e}"))?;
        let shared_exec = Arc::new(
            SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc)
                .with_policy_resolver(StaticPolicyResolver(exec_policy))
                .build(),
        );
        let load_exec = SharedArcExecutor(Arc::clone(&shared_exec));
        let report_exec = Arc::clone(&shared_exec);
        let reset_exec = Arc::clone(&shared_exec);
        let report_hook: microinfer_runtime_spi::BenchReportHook =
            Arc::new(move || report_exec.bench_report());
        let reset_hook: microinfer_runtime_spi::BenchResetHook =
            Arc::new(move || reset_exec.reset_bench());

        microinfer_runtime_spi::InferCli::run_with_bench(
            move |source, id, path, profile, merged_toml| {
                let kind = match source {
                    microinfer_runtime_spi::ModelSource::Safetensors => {
                        microinfer_model_handler::ModelSourceKind::Safetensors
                    }
                    microinfer_runtime_spi::ModelSource::Gguf => {
                        microinfer_model_handler::ModelSourceKind::Gguf
                    }
                };
                microinfer_model_handler::ModelHandler::load_native_with_cache_and_workload(
                    kind,
                    id,
                    path,
                    profile,
                    merged_toml,
                    1,
                    load_exec,
                )
            },
            |cfg| match cfg.throttle().provider() {
                "semaphore" => Ok(microinfer_throttle_handler::ThrottleHandler::with_capacity(
                    cfg.throttle().semaphore().max_concurrent(),
                )),
                other => anyhow::bail!(
                    "Unknown [throttle].provider '{}' (expected: semaphore)",
                    other
                ),
            },
            || {
                let threads = std::thread::available_parallelism()
                    .map(usize::from)
                    .unwrap_or(1);
                let _ = microinfer_thread_config_handler::ThreadConfigHandler::apply(threads);
            },
            Some(report_hook),
            Some(reset_hook),
        )
    }

    /// Probe host hardware, register workload/LoRA SPIs, and run any [`swe_cli::Cli`].
    pub fn run_cli<C: swe_cli::Cli>() -> anyhow::Result<()> {
        Self::run_cli_with_env::<C>(None, None)
    }

    /// Probe host hardware, register workload/LoRA SPIs, and run any [`swe_cli::Cli`]
    /// using configuration values resolved at the `bin` boundary.
    pub fn run_cli_with_env<C: swe_cli::Cli>(
        bench_env: Option<String>,
        lora_specs: Option<String>,
    ) -> anyhow::Result<()> {
        Self::init_runtime(bench_env, lora_specs)?;
        <C as swe_cli::Cli>::run()
    }

    fn init_runtime(
        bench_env: Option<String>,
        lora_specs: Option<String>,
    ) -> anyhow::Result<BenchPolicy> {
        let profile = SpiHardwareSvc::builder(SpiHardwareSvc)
            .build()
            .probe_profile()
            .context("failed to probe host hardware profile via SpiHardwareSvc")?;

        let bench_policy = Self::resolve_bench_policy(bench_env.as_deref())?;

        if let Some(specs) = lora_specs {
            let mut provider = llmlora_multilora_spi::MultiLoraProvider::new(&profile);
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
            llmodel_model_handler::ModelEngineHandler::register_lora::<
                llmodel_model_cpu_spi::SpiModelEngineSvc,
                _,
            >(llmodel_model_api::RegisterLoraModelEngineRequest::new(provider))
            .map_err(|e| anyhow::anyhow!("failed to register LoRA provider: {e}"))?;
        }

        Ok(bench_policy)
    }
}


