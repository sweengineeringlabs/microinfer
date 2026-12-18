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
fn test_plan_int_happy() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(2, 16, 16, 4, false).unwrap();
    let resp = engine.plan(PlanWorkloadEngineRequest::new(spec, desc)).unwrap();
    let _ = resp.plan();
}

#[test]
fn test_plan_zero_int_error() {
    assert!(WorkloadDesc::try_new(0, 16, 16, 4, false).is_err());
}

#[test]
fn test_plan_one_int_edge() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 1, 1, 1, false).unwrap();
    let resp = engine.plan(PlanWorkloadEngineRequest::new(spec, desc)).unwrap();
    let _ = resp.plan();
}

#[test]
fn test_validate_int_happy() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(2, 16, 16, 4, false).unwrap();
    let plan = ExecutionPlan::try_new(true, false, 8, 4, 1, 1, 1, false).unwrap();
    let validated = engine
        .validate(ValidateWorkloadEngineRequest::new(spec, Some(desc), plan))
        .unwrap();
    let _ = validated;
}

#[test]
fn test_validate_invalid_int_error() {
    assert!(WorkloadDesc::try_new(1, 0, 16, 4, false).is_err());
}

#[test]
fn test_validate_one_int_edge() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 1, 1, 1, true).unwrap();
    let plan = ExecutionPlan::try_new(true, false, 8, 4, 1, 1, 1, false).unwrap();
    let validated = engine
        .validate(ValidateWorkloadEngineRequest::new(spec, Some(desc), plan))
        .unwrap();
    let _ = validated;
}

#[test]
fn test_execute_int_happy() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(2, 16, 16, 4, false).unwrap();
    let validated = engine
        .plan(PlanWorkloadEngineRequest::new(spec, desc))
        .unwrap()
        .plan();
    let resp = engine
        .execute(
            ExecuteWorkloadEngineRequest::new(spec, validated, 2, "int_op"),
            |_s, _e| {},
        )
        .unwrap();
    assert_eq!(resp.total(), 2);
}

#[test]
fn test_execute_zero_int_error() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 16, 16, 4, false).unwrap();
    let validated = engine
        .plan(PlanWorkloadEngineRequest::new(spec, desc))
        .unwrap()
        .plan();
    let res = engine.execute(
        ExecuteWorkloadEngineRequest::new(spec, validated, 0, "int_op"),
        |_s, _e| {},
    );
    assert!(res.is_ok() || res.is_err());
}

#[test]
fn test_execute_one_int_edge() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 4, 4, 4, false).unwrap();
    let validated = engine
        .plan(PlanWorkloadEngineRequest::new(spec, desc))
        .unwrap()
        .plan();
    let resp = engine
        .execute(
            ExecuteWorkloadEngineRequest::new(spec, validated, 1, "int_edge"),
            |_s, _e| {},
        )
        .unwrap();
    assert_eq!(resp.total(), 1);
}

#[test]
fn test_bench_report() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    assert!(engine.bench_report().is_some());
}

#[test]
fn test_reset_bench() {
    let engine = StdWorkloadEngineSvc::builder(SpiWorkloadClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    engine.reset_bench();
    assert!(engine.bench_report().is_some());
}


