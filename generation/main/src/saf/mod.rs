//! Facade re-exports for inference-generation

pub use crate::api::{
    CompletionParams, GenerationConfig, GenerationError, GenerationResult, TextCompleter,
    ToolCallConstraint,
};
pub use crate::core::generator::{Generator, PrefixCacheEntry, SharedPrefixCache};
pub use crate::core::sampling::{
    SamplingBuffer, apply_repetition_penalty, apply_top_k, apply_top_p, apply_top_p_buffered,
    argmax, compute_log_probs, sample_categorical, top_n_indices,
};
