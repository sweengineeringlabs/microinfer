use std::time::Duration;

use super::boxed_model::BoxedModel;
use super::semaphore_throttle::SemaphoreThrottle;
use crate::Model;
use crate::traits::Throttle;

/// Shared application state behind `Arc` for axum handlers.
pub struct AppState<M: Model = BoxedModel, T: Throttle = SemaphoreThrottle> {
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

impl<M: Model, T: Throttle> AppState<M, T> {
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
