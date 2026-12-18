use infer_workload_engine_api::{
    BenchReport, ExecuteWorkloadEngineRequest, ExecuteWorkloadEngineResponse,
    PlanWorkloadEngineRequest, PlanWorkloadEngineResponse, ValidateWorkloadEngineRequest,
    ValidatedPlan, WorkloadEngine, WorkloadEngineError,
};
use std::sync::Arc;

/// Shared [`WorkloadEngine`] handle allowing `llmodel_llmodel_lib::kernel` and `swe_ml_tensor`
/// to report into a single [`BenchReport`] instance.
pub(crate) struct SharedWorkloadEngine<T>(Arc<T>);

impl<T: WorkloadEngine> WorkloadEngine for SharedWorkloadEngine<T> {
    fn plan(
        &self,
        req: PlanWorkloadEngineRequest,
    ) -> Result<PlanWorkloadEngineResponse, WorkloadEngineError> {
        self.0.plan(req)
    }

    fn validate(
        &self,
        req: ValidateWorkloadEngineRequest,
    ) -> Result<ValidatedPlan, WorkloadEngineError> {
        self.0.validate(req)
    }

    fn execute<F: Fn(usize, usize) + Sync>(
        &self,
        req: ExecuteWorkloadEngineRequest,
        f: F,
    ) -> Result<ExecuteWorkloadEngineResponse, WorkloadEngineError> {
        self.0.execute(req, f)
    }

    fn bench_report(&self) -> Option<BenchReport> {
        self.0.bench_report()
    }

    fn reset_bench(&self) {
        self.0.reset_bench()
    }
}

impl<T: WorkloadEngine + 'static> From<Arc<T>> for SharedWorkloadEngine<T> {
    fn from(engine: Arc<T>) -> Self {
        Self(engine)
    }
}


