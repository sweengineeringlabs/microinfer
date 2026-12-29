use std::time::Duration;

use microinfer_model_api::InferenceModel;
use microinfer_throttle_api::Throttle;
use synchronous_workload_pattern::BenchReport;
use synchronous_workload_pattern::executor::WorkloadExecutor;

/// Shared application state for axum HTTP handlers.
pub struct AppState<M: InferenceModel, T: Throttle, W: WorkloadExecutor> {
    model: M,
    throttle: T,
    /// Per-request wall-clock cap. `None` means no deadline.
    request_timeout: Option<Duration>,
    /// Optional n-gram size for greedy prompt-lookup speculative decoding.
    spec_ngram: Option<usize>,
    /// Maximum batch size for continuous batched decoding.
    max_batch_size: usize,
    bench_executor: Option<W>,
}

impl<M: InferenceModel, T: Throttle, W: WorkloadExecutor> AppState<M, T, W> {
    /// Construct shared application state.
    pub fn new(
        model: M,
        throttle: T,
        request_timeout: Option<Duration>,
        spec_ngram: Option<usize>,
        max_batch_size: usize,
        bench_executor: Option<W>,
    ) -> Self {
        Self {
            model,
            throttle,
            request_timeout,
            spec_ngram,
            max_batch_size,
            bench_executor,
        }
    }

    /// Borrow the loaded model.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Borrow the admission-control throttle.
    pub fn throttle(&self) -> &T {
        &self.throttle
    }

    /// Per-request wall-clock timeout, if configured.
    pub fn request_timeout(&self) -> Option<Duration> {
        self.request_timeout
    }

    /// Optional n-gram size for greedy prompt-lookup speculative decoding.
    pub fn spec_ngram(&self) -> Option<usize> {
        self.spec_ngram
    }

    /// Maximum batch size for continuous batched decoding.
    pub fn max_batch_size(&self) -> usize {
        self.max_batch_size
    }

    /// Read the live `workload-engine` [`BenchReport`], if telemetry collection is active.
    pub fn bench_report(&self) -> Option<BenchReport> {
        self.bench_executor.as_ref().and_then(WorkloadExecutor::bench_report)
    }

    /// Reset all `workload-engine` benchmark counters, if configured.
    pub fn reset_bench(&self) {
        if let Some(ref w) = self.bench_executor {
            w.reset_bench();
        }
    }
}
