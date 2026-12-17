use infer_hardware_api::HardwareSpec;
use infer_workload_engine_api::{
    BenchPolicy, ExecuteWorkloadEngineRequest, PlanWorkloadEngineRequest,
    ValidateWorkloadEngineRequest, WorkloadClassifier, WorkloadDesc, WorkloadEngine,
    WorkloadEngineBuilder, WorkloadEngineSvc,
};
use infer_workload_engine_std::StdWorkloadEngineSvc;

struct TestClassifier;
impl WorkloadClassifier for TestClassifier {
    fn is_bandwidth_bound(_op: &str, _m: usize) -> bool {
        true
    }
}

#[test]
fn test_workload_engine_plan_happy() {
    let engine = StdWorkloadEngineSvc::builder(TestClassifier).build();
    let spec = HardwareSpec::default();
    let desc = WorkloadDesc::try_new(1, 32, 32, 8, true).unwrap();
    let resp = engine.plan(PlanWorkloadEngineRequest::new(spec, desc)).unwrap();
    assert!(resp.plan().threads() >= 1);
}

#[test]
fn test_workload_engine_validate_happy() {
    let engine = StdWorkloadEngineSvc::builder(TestClassifier).build();
    let spec = HardwareSpec::default();
    let desc = WorkloadDesc::try_new(1, 32, 32, 8, true).unwrap();
    let plan = engine.plan(PlanWorkloadEngineRequest::new(spec, desc)).unwrap().plan();
    let validated = engine.validate(ValidateWorkloadEngineRequest::new(spec, plan)).unwrap();
    assert!(validated.threads() >= 1);
}

#[test]
fn test_workload_engine_execute_happy() {
    let engine = StdWorkloadEngineSvc::builder(TestClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    let spec = HardwareSpec::default();
    let desc = WorkloadDesc::try_new(4, 32, 32, 8, true).unwrap();
    let validated = engine.plan(PlanWorkloadEngineRequest::new(spec, desc)).unwrap().plan();
    let resp = engine
        .execute(ExecuteWorkloadEngineRequest::new(spec, validated, 4, "test_op"), |_s, _e| {})
        .unwrap();
    assert!(resp.items_processed() == 4);
}

#[test]
fn test_workload_engine_bench_report_happy() {
    let engine = StdWorkloadEngineSvc::builder(TestClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    assert!(engine.bench_report().is_some());
}

#[test]
fn test_workload_engine_reset_bench_happy() {
    let engine = StdWorkloadEngineSvc::builder(TestClassifier)
        .with_bench_policy(BenchPolicy::Collect)
        .build();
    engine.reset_bench();
    assert_eq!(engine.bench_report().unwrap().total_calls, 0);
}
