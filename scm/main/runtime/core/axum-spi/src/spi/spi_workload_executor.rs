use std::sync::Arc;
use synchronous_workload_pattern::{
    BenchReport, ExecuteChunksWorkloadExecutorRequest, ExecuteChunksWorkloadExecutorResponse,
    ForEachWorkloadExecutorRequest, ForEachWorkloadExecutorResponse, RunWorkloadExecutorRequest,
    RunWorkloadExecutorResponse, WorkChunk, WorkloadExecutor, WorkloadExecutorError,
};

/// Shared [`WorkloadExecutor`] handle allowing `llmodel-kernel` and `llmtensor`
/// to report into a single [`BenchReport`] instance.
pub struct SpiWorkloadExecutor<T>(Arc<T>);

impl<T> Clone for SpiWorkloadExecutor<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T: WorkloadExecutor> WorkloadExecutor for SpiWorkloadExecutor<T> {
    fn run<R, F: FnOnce() -> R>(
        &self,
        req: RunWorkloadExecutorRequest,
        f: F,
    ) -> Result<RunWorkloadExecutorResponse<R>, WorkloadExecutorError> {
        self.0.run(req, f)
    }

    fn for_each<Item: Send, F: Fn(&mut Item) + Sync>(
        &self,
        req: ForEachWorkloadExecutorRequest,
        items: &mut [Item],
        f: F,
    ) -> Result<ForEachWorkloadExecutorResponse, WorkloadExecutorError> {
        self.0.for_each(req, items, f)
    }

    fn execute_chunks<F: Fn(WorkChunk) + Sync>(
        &self,
        req: ExecuteChunksWorkloadExecutorRequest,
        f: F,
    ) -> Result<ExecuteChunksWorkloadExecutorResponse, WorkloadExecutorError> {
        self.0.execute_chunks(req, f)
    }

    fn bench_report(&self) -> Option<BenchReport> {
        self.0.bench_report()
    }

    fn reset_bench(&self) {
        self.0.reset_bench()
    }
}

impl<T: WorkloadExecutor + 'static> From<Arc<T>> for SpiWorkloadExecutor<T> {
    fn from(engine: Arc<T>) -> Self {
        Self(engine)
    }
}
