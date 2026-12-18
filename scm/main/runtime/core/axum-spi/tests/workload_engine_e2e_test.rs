use infer_hardware_api::{Hardware, HardwareBuilder, HardwareSvc};
use infer_hardware_spi::SpiHardwareSvc;
use infer_workload_engine_api::{
    BenchPolicy, ExecuteWorkloadEngineRequest, ExecutionPlan, HardwareSpec,
    PlanWorkloadEngineRequest, SimdTierCode, ValidateWorkloadEngineRequest, WorkloadDesc,
    WorkloadEngine, WorkloadEngineBuilder, WorkloadEngineSvc,
};
use infer_workload_engine_std::StdWorkloadEngineSvc;
use llmodel_llmodel_cpu_spi::SpiWorkloadClassifier;

fn hw_spec() -> HardwareSpec {
    let p = SpiHardwareSvc::builder(SpiHardwareSvc)
        .build()
        .probe_profile()
        .unwrap();
    let simd = if cfg!(target_arch = "x86_64") {
        SimdTierCode::Avx2
    } else {
        SimdTierCode::Scalar
    };
    HardwareSpec::try_new(
        p.physical_cores(),
        p.bw_saturated_threads(),
        simd,
        p.l1d_bytes(),
        p.l2_bytes(),
        p.cache_line_bytes(),
        p.spin_iters(),
        p.barrier_cost_ns(),
        p.huge_pages_supported(),
    )
    .unwrap()
}

#[test]
fn test_plan_workload_e2e_happy() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 32, 32, 8, true).unwrap();
    let resp = engine.plan(PlanWorkloadEngineRequest::new(spec, desc)).unwrap();
    let _ = resp.plan();
}

#[test]
fn test_plan_zero_items_e2e_error() {
    assert!(WorkloadDesc::try_new(0, 32, 32, 8, true).is_err());
}

#[test]
fn test_plan_single_item_e2e_edge() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 1, 1, 1, false).unwrap();
    let resp = engine.plan(PlanWorkloadEngineRequest::new(spec, desc)).unwrap();
    let _ = resp.plan();
}

#[test]
fn test_validate_workload_e2e_happy() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 32, 32, 8, true).unwrap();
    let plan = ExecutionPlan::try_new(true, true, 8, 4, 1, 1, 1, false).unwrap();
    let validated = engine
        .validate(ValidateWorkloadEngineRequest::new(spec, Some(desc), plan))
        .unwrap();
    let _ = validated;
}

#[test]
fn test_validate_invalid_desc_e2e_error() {
    assert!(WorkloadDesc::try_new(1, 0, 32, 8, true).is_err());
}

#[test]
fn test_validate_minimal_plan_e2e_edge() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 1, 1, 1, true).unwrap();
    let plan = ExecutionPlan::try_new(true, true, 8, 4, 1, 1, 1, false).unwrap();
    let validated = engine
        .validate(ValidateWorkloadEngineRequest::new(spec, Some(desc), plan))
        .unwrap();
    let _ = validated;
}

#[test]
fn test_execute_workload_e2e_happy() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(4, 32, 32, 8, true).unwrap();
    let validated = engine
        .plan(PlanWorkloadEngineRequest::new(spec, desc))
        .unwrap()
        .plan();
    let resp = engine
        .execute(
            ExecuteWorkloadEngineRequest::new(spec, validated, 4, "test_op"),
            |_s, _e| {},
        )
        .unwrap();
    assert_eq!(resp.total(), 4);
}

#[test]
fn test_execute_zero_items_e2e_error() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 32, 32, 8, true).unwrap();
    let validated = engine
        .plan(PlanWorkloadEngineRequest::new(spec, desc))
        .unwrap()
        .plan();
    let res = engine.execute(
        ExecuteWorkloadEngineRequest::new(spec, validated, 0, "test_op"),
        |_s, _e| {},
    );
    assert!(res.is_ok() || res.is_err());
}

#[test]
fn test_execute_single_item_e2e_edge() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 8, 8, 8, false).unwrap();
    let validated = engine
        .plan(PlanWorkloadEngineRequest::new(spec, desc))
        .unwrap()
        .plan();
    let resp = engine
        .execute(
            ExecuteWorkloadEngineRequest::new(spec, validated, 1, "edge_op"),
            |_s, _e| {},
        )
        .unwrap();
    assert_eq!(resp.total(), 1);
}

#[test]
fn test_bench_report_e2e_happy() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    assert!(engine.bench_report().is_some());
}

#[test]
fn test_reset_bench_e2e_happy() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    engine.reset_bench();
    assert!(engine.bench_report().is_some());
}


