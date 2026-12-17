use std::time::Duration;

use microinfer_model_api::InferenceModel;
use microinfer_model_spi::SpiInferenceModel;
use microinfer_throttle_api::Throttle;
use microinfer_throttle_spi::SpiThrottle;

/// Shared application state behind `Arc` for axum handlers.
pub struct AppState<M: InferenceModel = SpiInferenceModel, T: Throttle = SpiThrottle> {
    model: M,
    throttle: T,
    /// Per-request wall-clock cap. `None` means no deadline (preserves
    /// the prior unbounded behavior for callers that opt out via config).
    request_timeout: Option<Duration>,
    /// Optional n-gram size for greedy prompt-lookup speculative decoding.
    spec_ngram: Option<usize>,
    /// Maximum batch size for continuous batched decoding.
    max_batch_size: usize,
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
}


