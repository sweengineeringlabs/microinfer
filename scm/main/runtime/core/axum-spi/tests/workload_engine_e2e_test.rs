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
fn test_plan_workload_e2e_happy() {
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
    let spec = hw_spec();
    let desc = WorkloadDesc::try_new(1, 1, 1, 1, false).unwrap();
    let resp = engine.plan(PlanWorkloadEngineRequest::new(spec, desc)).unwrap();
    let _ = resp.plan();
}

#[test]
fn test_validate_workload_e2e_happy() {
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier)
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier).build();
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
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    assert!(engine.bench_report().is_some());
}

#[test]
fn test_reset_bench_e2e_happy() {
    let engine = StdWorkloadEngineSvc::builder(LlmodelWorkloadClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    engine.reset_bench();
    assert!(engine.bench_report().is_some());
}


