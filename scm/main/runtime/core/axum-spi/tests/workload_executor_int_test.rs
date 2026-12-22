use std::sync::atomic::{AtomicUsize, Ordering};
use synchronous_workload_pattern::{
    ExecuteChunksWorkloadExecutorRequest, ForEachWorkloadExecutorRequest,
    RunWorkloadExecutorRequest, Workload, WorkloadExecutor, WorkloadExecutorBuilder,
    WorkloadExecutorSvc,
};
use synchronous_workload_rayon_spi::SpiWorkloadExecutorSvc;

#[test]
fn test_run_int_happy() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let w = Workload::try_new("int_run").unwrap();
    let resp = engine.run(RunWorkloadExecutorRequest::new(w), || 7usize).unwrap();
    assert_eq!(*resp.value(), 7);
}

#[test]
fn test_run_int_error() {
    assert!(Workload::try_new("").is_err());
}

#[test]
fn test_run_int_edge() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let w = Workload::try_new("int_run_edge").unwrap();
    let resp = engine.run(RunWorkloadExecutorRequest::new(w), || 1usize).unwrap();
    assert_eq!(*resp.value(), 1);
}

#[test]
fn test_for_each_int_happy() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let mut data: Vec<u32> = (0..32).collect();
    let w = Workload::try_new("int_for_each").unwrap();
    let resp = engine
        .for_each(ForEachWorkloadExecutorRequest::new(w), &mut data, |x| *x += 1)
        .unwrap();
    assert_eq!(resp.items_processed(), 32);
    assert_eq!(data[0], 1);
}

#[test]
fn test_for_each_int_error() {
    assert!(Workload::try_new("   ").is_err());
}

#[test]
fn test_for_each_int_edge() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let mut data: Vec<u32> = vec![3];
    let w = Workload::try_new("int_for_each_edge").unwrap();
    let resp = engine
        .for_each(ForEachWorkloadExecutorRequest::new(w), &mut data, |x| *x *= 3)
        .unwrap();
    assert_eq!(resp.items_processed(), 1);
    assert_eq!(data[0], 9);
}

#[test]
fn test_execute_chunks_int_happy() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let w = Workload::sized("int_chunks", 64).unwrap();
    let count = AtomicUsize::new(0);
    let resp = engine
        .execute_chunks(ExecuteChunksWorkloadExecutorRequest::new(w), |chunk| {
            count.fetch_add(chunk.end() - chunk.start(), Ordering::Relaxed);
        })
        .unwrap();
    assert_eq!(resp.items_processed(), 64);
    assert_eq!(count.load(Ordering::Relaxed), 64);
}

#[test]
fn test_execute_chunks_int_error() {
    assert!(Workload::sized("int_zero", 0).is_err());
}

#[test]
fn test_execute_chunks_int_edge() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let w = Workload::sized("int_edge", 1).unwrap();
    let resp = engine
        .execute_chunks(ExecuteChunksWorkloadExecutorRequest::new(w), |_chunk| {})
        .unwrap();
    assert_eq!(resp.items_processed(), 1);
}

#[test]
fn test_bench_report_int_happy() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    engine.reset_bench();
    assert!(engine.bench_report().is_some());
}
