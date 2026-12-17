//! Facade re-exports for inference-generation

pub use crate::generation::api::{GenerationConfig, GenerationError, GenerationResult};
pub use crate::generation::core::generator::{Generator, PrefixCacheEntry, SharedPrefixCache};
pub use crate::generation::core::sampling::{
    SamplingBuffer, apply_repetition_penalty, apply_top_k, apply_top_p, apply_top_p_buffered,
    argmax, compute_log_probs, sample_categorical, top_n_indices,
};
