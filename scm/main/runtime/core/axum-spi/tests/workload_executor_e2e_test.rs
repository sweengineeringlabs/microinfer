use std::sync::atomic::{AtomicUsize, Ordering};
use synchronous_workload_pattern::executor::{ExecuteWorkloadExecutorRequest, WorkloadExecutor};
use synchronous_workload_pattern::{Work, Workload, WorkloadExecutorBuilder, WorkloadExecutorSvc};
use synchronous_workload_std::StdWorkloadExecutorSvc;

fn make_engine() -> impl WorkloadExecutor {
    StdWorkloadExecutorSvc::builder(
        StdWorkloadExecutorSvc::default(),
        StdWorkloadExecutorSvc::default(),
        StdWorkloadExecutorSvc::default(),
        StdWorkloadExecutorSvc::default(),
    )
    .build()
}

#[test]
fn test_run_e2e_happy() {
    let engine = make_engine();
    let w = Workload::try_new("e2e_run").unwrap();
    let resp = engine
        .execute(ExecuteWorkloadExecutorRequest::new(w), Work::unit(|| 42usize))
        .unwrap();
    assert_eq!(*resp.value(), 42);
}

#[test]
fn test_run_e2e_error() {
    assert!(Workload::try_new("   ").is_err());
}

#[test]
fn test_run_e2e_edge() {
    let engine = make_engine();
    let w = Workload::try_new("e2e_run_edge").unwrap();
    let resp = engine
        .execute(ExecuteWorkloadExecutorRequest::new(w), Work::unit(|| 0usize))
        .unwrap();
    assert_eq!(*resp.value(), 0);
}

#[test]
fn test_for_each_e2e_happy() {
    let engine = make_engine();
    let mut data: Vec<u32> = (0..64).collect();
    let w = Workload::costed("e2e_for_each", data.len(), 1).unwrap();
    let resp = engine
        .execute(
            ExecuteWorkloadExecutorRequest::new(w),
            Work::items(&mut data, |x| *x *= 2),
        )
        .unwrap();
    assert_eq!(*resp.value(), 64);
    assert_eq!(data[10], 20);
}

#[test]
fn test_for_each_e2e_error() {
    assert!(Workload::try_new("").is_err());
}

#[test]
fn test_execute_e2e_error() {
    assert!(Workload::try_new("   ").is_err());
}

#[test]
fn test_execute_e2e_edge() {
    let engine = make_engine();
    let w = Workload::try_new("e2e_execute_edge").unwrap();
    let resp = engine
        .execute(ExecuteWorkloadExecutorRequest::new(w), Work::unit(|| 0usize))
        .unwrap();
    assert_eq!(*resp.value(), 0);
}

#[test]
fn test_execute_chunks_e2e_happy() {
    let engine = make_engine();
    let sum = AtomicUsize::new(0);
    let w = Workload::costed("e2e_chunks", 100, 1).unwrap();
    let resp = engine
        .execute(
            ExecuteWorkloadExecutorRequest::new(w),
            Work::range(|chunk| {
                sum.fetch_add(chunk.end() - chunk.start(), Ordering::Relaxed);
            }),
        )
        .unwrap();
    assert_eq!(*resp.value(), 100);
    assert_eq!(sum.load(Ordering::Relaxed), 100);
}
