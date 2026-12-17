//! ```compile_fail
//! use microinfer_serve_spi::generation::vo::CompletionParams;
//! ```
//! # microinfer-serve-spi::generation
//!
//! Text generation engine — sampling, streaming, prefix caching, and chat templates.

mod error;
mod spi;
mod traits;
mod vo;

pub use error::{GenerationError, GenerationResult};
#[cfg(test)]
pub(crate) use spi::sampling_buffer;
pub(crate) use spi::Generator;
pub use traits::TextCompleter;
pub use vo::{
    CompletionParams, GenerationConfig, PrefixCacheEntry, SharedPrefixCache, ToolCallConstraint,
};
