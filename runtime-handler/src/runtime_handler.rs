use anyhow::{Context, bail};
use infer_hardware_api::{Hardware, HardwareBuilder, HardwareSvc};
use infer_hardware_spi::SpiHardwareSvc;
use infer_workload_engine_api::{
    BenchPolicy, BenchReport, ExecuteWorkloadEngineRequest, ExecuteWorkloadEngineResponse,
    PlanWorkloadEngineRequest, PlanWorkloadEngineResponse, ValidateWorkloadEngineRequest,
    ValidatedPlan, WorkloadEngine, WorkloadEngineBuilder, WorkloadEngineError, WorkloadEngineSvc,
};
use infer_workload_engine_std::StdWorkloadEngineSvc;
use std::sync::Arc;

struct SharedWorkloadEngine<T>(Arc<T>);

impl<T: WorkloadEngine> WorkloadEngine for SharedWorkloadEngine<T> {
    fn plan(
        &self,
        req: PlanWorkloadEngineRequest,
    ) -> Result<PlanWorkloadEngineResponse, WorkloadEngineError> {
        self.0.plan(req)
    }

    fn validate(
        &self,
        req: ValidateWorkloadEngineRequest,
    ) -> Result<ValidatedPlan, WorkloadEngineError> {
        self.0.validate(req)
    }

    fn execute<F: Fn(usize, usize) + Sync>(
        &self,
        req: ExecuteWorkloadEngineRequest,
        f: F,
    ) -> Result<ExecuteWorkloadEngineResponse, WorkloadEngineError> {
        self.0.execute(req, f)
    }

    fn bench_report(&self) -> Option<BenchReport> {
        self.0.bench_report()
    }

    fn reset_bench(&self) {
        self.0.reset_bench()
    }
}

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

fn resolve_bench_policy() -> anyhow::Result<BenchPolicy> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--bench-workload" {
            if let Some(val) = args.next() {
                return parse_bench_policy(&val);
            }
        } else if let Some(val) = arg.strip_prefix("--bench-workload=") {
            return parse_bench_policy(val);
        }
    }
    if let Ok(val) = std::env::var("INFER_BENCH_WORKLOAD") {
        return parse_bench_policy(&val);
    }
    Ok(BenchPolicy::Disabled)
}

/// Stateless startup handler that probes hardware, registers the workload engine,
/// and launches [`inference_runtime::InferCli`].
#[derive(Debug, Default, Clone, Copy)]
pub struct RuntimeHandler;

impl RuntimeHandler {
    /// Probe host hardware via [`SpiHardwareSvc`], register [`StdWorkloadEngineSvc`]
    /// with [`llmmodel_kernel::LlmodelWorkloadClassifier`], and run the default `InferCli`.
    pub fn run() -> anyhow::Result<()> {
        Self::run_cli::<inference_runtime::InferCli>()
    }

    /// Probe host hardware, register workload/LoRA SPIs, and run any [`swe_cli::Cli`].
    pub fn run_cli<C: swe_cli::Cli>() -> anyhow::Result<()> {
        let profile = SpiHardwareSvc::builder(SpiHardwareSvc)
            .build()
            .probe_profile()
            .context("failed to probe host hardware profile via SpiHardwareSvc")?;
        llmmodel_kernel::register_hardware_profile(profile.clone());
        swe_ml_tensor::register_hardware_profile(profile.clone());

        let bench_policy = resolve_bench_policy()?;
        let engine = Arc::new(
            StdWorkloadEngineSvc::builder(llmmodel_kernel::LlmodelWorkloadClassifier)
                .with_bench_policy(bench_policy)
                .build(),
        );
        llmmodel_kernel::register_workload_engine(SharedWorkloadEngine(Arc::clone(&engine)));
        swe_ml_tensor::register_workload_engine(SharedWorkloadEngine(engine));

        if let Ok(specs) = std::env::var("INFER_LORA_ADAPTERS") {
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
            llmmodel_layers::register_lora_provider(provider);
        }

        <C as swe_cli::Cli>::run()
    }
}
