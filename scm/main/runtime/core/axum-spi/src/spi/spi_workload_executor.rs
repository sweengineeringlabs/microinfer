use std::sync::Arc;
use synchronous_workload_pattern::executor::{
    ExecuteError, ExecuteWorkloadExecutorRequest, ExecuteWorkloadExecutorResponse,
    WorkloadExecutor,
};
use synchronous_workload_pattern::{BenchReport, Work, WorkChunk};

/// Shared [`WorkloadExecutor`] handle allowing `llmodel` and `llmtensor`
/// to report into a single [`BenchReport`] instance.
pub struct SpiWorkloadExecutor<T>(Arc<T>);

impl<T> Clone for SpiWorkloadExecutor<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T: WorkloadExecutor> WorkloadExecutor for SpiWorkloadExecutor<T> {
    fn execute<'a, Item, R, FUnit, FItems, FRange, FMap>(
        &self,
        req: ExecuteWorkloadExecutorRequest,
        work: Work<'a, Item, FUnit, FItems, FRange, FMap>,
    ) -> Result<ExecuteWorkloadExecutorResponse<R>, ExecuteError>
    where
        Item: Send,
        FUnit: FnOnce() -> R,
        FItems: Fn(&mut Item) + Sync,
        FRange: Fn(WorkChunk) + Sync,
        FMap: FnOnce(usize) -> R,
    {
        self.0.execute(req, work)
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
