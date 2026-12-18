use anyhow::{Context, bail};
use infer_hardware_api::{Hardware, HardwareBuilder, HardwareSvc};
use infer_hardware_spi::SpiHardwareSvc;
use infer_workload_engine_api::{BenchPolicy, WorkloadEngineBuilder, WorkloadEngineSvc};
use infer_workload_engine_std::StdWorkloadEngineSvc;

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

    /// Probe host hardware via [`SpiHardwareSvc`], register [`StdWorkloadEngineSvc`]
    /// with [`llmmodel_spi::kernel::LlmodelWorkloadClassifier`], and run the default `InferCli`.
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
        struct DummyPool;
        impl llmtensor_tensor_api::pool::PoolOps for DummyPool {
            fn len(&self) -> usize { 0 }
            fn is_empty(&self) -> bool { true }
        }
        let seed = llmtensor_tensor_handler::TensorHandler::open(DummyPool)
            .map_err(|e| anyhow::anyhow!("open tensor handler: {e}"))?;
        let cache = microinfer_prefix_cache_handler::PrefixCacheHandler::open_in_memory(1);
        microinfer_runtime_spi::Cli::run_with(
            seed.clone(),
            move |path| {
                use llmmodel_spi::io::LoadTensors;
                Ok(llmmodel_spi::io::SafeTensorsStore.load(&seed, path)?)
            },
            cache,
        )
    }

    /// Run default `InferCli` with environment configuration passed from the `bin` boundary.
    pub fn run_with_env(bench_env: Option<String>, lora_specs: Option<String>) -> anyhow::Result<()> {
        Self::init_runtime(bench_env, lora_specs)?;
        microinfer_runtime_spi::InferCli::run_with(
            |source, id, path, profile, merged_toml| {
                let kind = match source {
                    microinfer_runtime_spi::ModelSource::Safetensors => {
                        microinfer_model_handler::ModelSourceKind::Safetensors
                    }
                    microinfer_runtime_spi::ModelSource::Gguf => {
                        microinfer_model_handler::ModelSourceKind::Gguf
                    }
                };
                microinfer_model_handler::ModelHandler::load_native_with_cache(
                    kind,
                    id,
                    path,
                    profile,
                    merged_toml,
                    1,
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
                use microinfer_thread_config_api::ThreadConfig;
                let _ = microinfer_thread_config_handler::ThreadConfigHandler::with_threads(0).apply();
            },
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

    fn init_runtime(bench_env: Option<String>, lora_specs: Option<String>) -> anyhow::Result<()> {
        let profile = SpiHardwareSvc::builder(SpiHardwareSvc)
            .build()
            .probe_profile()
            .context("failed to probe host hardware profile via SpiHardwareSvc")?;

        let bench_policy = Self::resolve_bench_policy(bench_env.as_deref())?;
        let engine = StdWorkloadEngineSvc::builder(llmmodel_spi::kernel::LlmodelWorkloadClassifier)
            .with_bench_policy(bench_policy)
            .build();
        microinfer_runtime_spi::InferCli::register_workload_engine(engine);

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
            llmmodel_spi::layers::register_lora_provider(provider);
        }

        Ok(())
    }
}


