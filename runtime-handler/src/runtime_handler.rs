use anyhow::Context;
use infer_hardware_api::{Hardware, HardwareBuilder, HardwareSvc};
use infer_hardware_spi::SpiHardwareSvc;
use infer_workload_engine_api::{WorkloadEngineBuilder, WorkloadEngineSvc};
use infer_workload_engine_std::StdWorkloadEngineSvc;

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

        let engine =
            StdWorkloadEngineSvc::builder(llmmodel_kernel::LlmodelWorkloadClassifier).build();
        llmmodel_kernel::register_workload_engine(engine);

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
