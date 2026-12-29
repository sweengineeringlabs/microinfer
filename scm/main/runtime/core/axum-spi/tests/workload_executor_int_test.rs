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
fn test_run_int_happy() {
    let engine = make_engine();
    let w = Workload::try_new("int_run").unwrap();
    let resp = engine
        .execute(ExecuteWorkloadExecutorRequest::new(w), Work::unit(|| 7usize))
        .unwrap();
    assert_eq!(*resp.value(), 7);
}

#[test]
fn test_run_int_error() {
    assert!(Workload::try_new("").is_err());
}

#[test]
fn test_run_int_edge() {
    let engine = make_engine();
    let w = Workload::try_new("int_run_edge").unwrap();
    let resp = engine
        .execute(ExecuteWorkloadExecutorRequest::new(w), Work::unit(|| 1usize))
        .unwrap();
    assert_eq!(*resp.value(), 1);
}

#[test]
fn test_for_each_int_happy() {
    let engine = make_engine();
    let mut data: Vec<u32> = (0..32).collect();
    let w = Workload::costed("int_for_each", data.len(), 1).unwrap();
    let resp = engine
        .execute(
            ExecuteWorkloadExecutorRequest::new(w),
            Work::items(&mut data, |x| *x += 1),
        )
        .unwrap();
    assert_eq!(*resp.value(), 32);
    assert_eq!(data[0], 1);
}

#[test]
fn test_for_each_int_error() {
    assert!(Workload::try_new("   ").is_err());
}

#[test]
fn test_execute_int_error() {
    assert!(Workload::try_new("").is_err());
}

#[test]
fn test_execute_int_edge() {
    let engine = make_engine();
    let w = Workload::try_new("int_execute_edge").unwrap();
    let resp = engine
        .execute(ExecuteWorkloadExecutorRequest::new(w), Work::unit(|| 1usize))
        .unwrap();
    assert_eq!(*resp.value(), 1);
}

#[test]
fn test_execute_chunks_int_happy() {
    let engine = make_engine();
    let count = AtomicUsize::new(0);
    let w = Workload::costed("int_chunks", 50, 1).unwrap();
    let resp = engine
        .execute(
            ExecuteWorkloadExecutorRequest::new(w),
            Work::range(|chunk| {
                count.fetch_add(chunk.end() - chunk.start(), Ordering::Relaxed);
            }),
        )
        .unwrap();
    assert_eq!(*resp.value(), 50);
    assert_eq!(count.load(Ordering::Relaxed), 50);
}
