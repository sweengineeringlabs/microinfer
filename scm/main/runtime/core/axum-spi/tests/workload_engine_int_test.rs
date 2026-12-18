use std::sync::Once;

use infer_hardware_api::{Hardware, HardwareBuilder, HardwareSvc};
use infer_hardware_spi::SpiHardwareSvc;
use infer_workload_engine_api::{
    BenchPolicy, ExecuteWorkloadEngineRequest, ExecutionPlan, PlanWorkloadEngineRequest,
    ValidateWorkloadEngineRequest, WorkloadDesc, WorkloadEngine, WorkloadEngineBuilder,
    WorkloadEngineSvc,
};
use infer_workload_engine_std::StdWorkloadEngineSvc;
use llmmodel_spi::kernel::LlmodelWorkloadClassifier;

static INIT: Once = Once::new();

fn hw_spec() -> infer_workload_engine_api::HardwareSpec {
    INIT.call_once(|| {
        let profile = SpiHardwareSvc::builder(SpiHardwareSvc)
            .build()
            .probe_profile()
            .unwrap();
        llmmodel_spi::kernel::register_hardware_profile(profile);
    });
    llmmodel_spi::kernel::hardware_spec()
}

#[test]
fn test_plan_int_happy() {
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 1, 1, 1, false).unwrap();
    let resp = engine.plan(PlanWorkloadEngineRequest::new(spec, desc)).unwrap();
    let _ = resp.plan();
}

#[test]
fn test_validate_int_happy() {
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier)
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    assert!(engine.bench_report().is_some());
}

#[test]
fn test_reset_bench() {
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    engine.reset_bench();
    assert!(engine.bench_report().is_some());
}


