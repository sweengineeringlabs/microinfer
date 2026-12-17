pub mod generator;
pub mod sampling;

#[cfg(test)]
pub(crate) fn init_test_runtime() {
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
