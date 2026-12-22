use std::sync::Arc;
use std::time::Duration;

use microinfer_model_api::InferenceModel;
use microinfer_throttle_api::Throttle;
use synchronous_workload_pattern::BenchReport;

pub type BenchReportHook = Arc<dyn Fn() -> Option<BenchReport> + Send + Sync>;
pub type BenchResetHook = Arc<dyn Fn() + Send + Sync>;

/// Shared application state behind `Arc` for axum handlers.
pub struct AppState<M: InferenceModel, T: Throttle> {
    model: M,
    throttle: T,
    /// Per-request wall-clock cap. `None` means no deadline (preserves
    /// the prior unbounded behavior for callers that opt out via config).
    request_timeout: Option<Duration>,
    /// Optional n-gram size for greedy prompt-lookup speculative decoding.
    spec_ngram: Option<usize>,
    /// Maximum batch size for continuous batched decoding.
    max_batch_size: usize,
    bench_report: Option<BenchReportHook>,
    bench_reset: Option<BenchResetHook>,
}

impl<M: InferenceModel, T: Throttle> AppState<M, T> {
    /// Construct shared application state.
    pub fn new(
        model: M,
        throttle: T,
        request_timeout: Option<Duration>,
        spec_ngram: Option<usize>,
        max_batch_size: usize,
    ) -> Self {
        Self {
            model,
            throttle,
            request_timeout,
            spec_ngram,
            max_batch_size,
            bench_report: None,
            bench_reset: None,
        }
    }

    /// Attach live `workload-engine` benchmark report & reset hooks.
    pub fn with_bench(
        mut self,
        report: Option<BenchReportHook>,
        reset: Option<BenchResetHook>,
    ) -> Self {
        self.bench_report = report;
        self.bench_reset = reset;
        self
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
        self.bench_report.as_ref().and_then(|f| f())
    }

    /// Reset all `workload-engine` benchmark counters, if configured.
    pub fn reset_bench(&self) {
        if let Some(ref f) = self.bench_reset {
            f();
        }
    }
}
