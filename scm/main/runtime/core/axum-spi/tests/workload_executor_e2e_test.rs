use std::sync::atomic::{AtomicUsize, Ordering};
use synchronous_workload_pattern::{
    ExecuteChunksWorkloadExecutorRequest, ForEachWorkloadExecutorRequest,
    RunWorkloadExecutorRequest, Workload, WorkloadExecutor, WorkloadExecutorBuilder,
    WorkloadExecutorSvc,
};
use synchronous_workload_rayon_spi::SpiWorkloadExecutorSvc;

#[test]
fn test_run_e2e_happy() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let w = Workload::try_new("e2e_run").unwrap();
    let resp = engine.run(RunWorkloadExecutorRequest::new(w), || 42usize).unwrap();
    assert_eq!(*resp.value(), 42);
}

#[test]
fn test_run_e2e_error() {
    assert!(Workload::try_new("   ").is_err());
}

#[test]
fn test_run_e2e_edge() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let w = Workload::try_new("e2e_run_edge").unwrap();
    let resp = engine.run(RunWorkloadExecutorRequest::new(w), || 0usize).unwrap();
    assert_eq!(*resp.value(), 0);
}

#[test]
fn test_for_each_e2e_happy() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let mut data: Vec<u32> = (0..64).collect();
    let w = Workload::try_new("e2e_for_each").unwrap();
    let resp = engine
        .for_each(ForEachWorkloadExecutorRequest::new(w), &mut data, |x| *x *= 2)
        .unwrap();
    assert_eq!(resp.items_processed(), 64);
    assert_eq!(data[10], 20);
}

#[test]
fn test_for_each_e2e_error() {
    assert!(Workload::try_new("").is_err());
}

#[test]
fn test_for_each_e2e_edge() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let mut data: Vec<u32> = vec![7];
    let w = Workload::try_new("e2e_for_each_edge").unwrap();
    let resp = engine
        .for_each(ForEachWorkloadExecutorRequest::new(w), &mut data, |x| *x += 1)
        .unwrap();
    assert_eq!(resp.items_processed(), 1);
    assert_eq!(data[0], 8);
}

#[test]
fn test_execute_chunks_e2e_happy() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let w = Workload::sized("e2e_chunks", 128).unwrap();
    let sum = AtomicUsize::new(0);
    let resp = engine
        .execute_chunks(ExecuteChunksWorkloadExecutorRequest::new(w), |chunk| {
            for i in chunk.start()..chunk.end() {
                sum.fetch_add(i + 1, Ordering::Relaxed);
            }
        })
        .unwrap();
    assert_eq!(resp.items_processed(), 128);
    assert_eq!(sum.load(Ordering::Relaxed), 128 * 129 / 2);
}

#[test]
fn test_execute_chunks_e2e_error() {
    assert!(Workload::sized("e2e_zero", 0).is_err());
}

#[test]
fn test_execute_chunks_e2e_edge() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    let w = Workload::sized("e2e_edge", 1).unwrap();
    let resp = engine
        .execute_chunks(ExecuteChunksWorkloadExecutorRequest::new(w), |_chunk| {})
        .unwrap();
    assert_eq!(resp.items_processed(), 1);
}

#[test]
fn test_bench_report_e2e_happy() {
    let engine = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
    engine.reset_bench();
    assert!(engine.bench_report().is_some());
}
