//! ```compile_fail
//! use microinfer_serve_spi::generation::vo::CompletionParams;
//! ```
//! # microinfer-serve-spi::generation
//!
//! Text generation engine — sampling, streaming, prefix caching, and chat templates.

mod error;
mod traits;
mod vo;

pub use error::{GenerationError, GenerationResult};
pub use traits::TextCompleter;
#[cfg(test)]
pub(crate) use vo::sampling_buffer;
pub use vo::{
    CompletionParams, GenerationConfig, Generator, PrefixCacheEntry, SamplingBuffer,
    SharedPrefixCache, ToolCallConstraint,
};
