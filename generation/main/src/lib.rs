//! # inference-generation
//!
//! Text generation engine — sampling, streaming, prefix caching, and chat templates.

mod api;
pub(crate) mod core;
mod saf;

pub use saf::*;

#[cfg(test)]
#[ctor::ctor]
fn init_test_runtime() {
    use infer_hardware_api::{Hardware, HardwareBuilder, HardwareSvc};
    use infer_hardware_spi::SpiHardwareSvc;
    use infer_workload_engine_api::{WorkloadEngineBuilder, WorkloadEngineSvc};
    use infer_workload_engine_std::StdWorkloadEngineSvc;

    let profile = SpiHardwareSvc::builder(SpiHardwareSvc)
        .build()
        .probe_profile()
        .expect("probe test hardware profile");
    llmmodel_kernel::register_hardware_profile(profile.clone());
    swe_ml_tensor::register_hardware_profile(profile);
    let engine = <StdWorkloadEngineSvc as WorkloadEngineSvc>::builder(
        llmmodel_kernel::LlmodelWorkloadClassifier,
    )
    .build();
    llmmodel_kernel::register_workload_engine(engine);
    let tensor_engine = <StdWorkloadEngineSvc as WorkloadEngineSvc>::builder(
        llmmodel_kernel::LlmodelWorkloadClassifier,
    )
    .build();
    swe_ml_tensor::register_workload_engine(tensor_engine);
}

/// ```compile_fail
/// use inference_generation::api::GenerationConfig;
/// ```
#[doc(hidden)]
pub fn _prove_api_is_private() {}

/// ```compile_fail
/// use inference_generation::core::generator::Generator;
/// ```
#[doc(hidden)]
pub fn _prove_core_is_private() {}

/// ```compile_fail
/// use inference_generation::saf::Generator;
/// ```
#[doc(hidden)]
pub fn _prove_saf_is_private() {}
