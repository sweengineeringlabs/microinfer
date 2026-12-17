//! # inference-generation
//!
//! Text generation engine — sampling, streaming, prefix caching, and chat templates.

mod api;
pub(crate) mod core;
mod saf;
mod traits;
mod vo;

pub use saf::*;
pub use traits::TextCompleter;
pub use vo::{CompletionParams, ToolCallConstraint};