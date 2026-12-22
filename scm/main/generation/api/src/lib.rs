//! # microinfer-generation-api
//!
//! Pure domain contract for text generation.

mod builder;
mod dto;
mod error;
mod traits;
mod vo;

pub use builder::{BuilderError, GeneratorBuilder};
pub use dto::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse,
};
pub use error::{GenerationError, GenerationResult};
pub use traits::{GeneratorSvc, TextCompleter};
pub use vo::{CompletionParams, PrefixCacheEntry, ToolCallConstraint};

/// ```compile_fail
/// use microinfer_generation_api::builder::GeneratorBuilder;
/// ```
#[doc(hidden)]
pub fn _prove_builder_is_private() {}

/// ```compile_fail
/// use microinfer_generation_api::dto::CompleteTextCompleterRequest;
/// ```
#[doc(hidden)]
pub fn _prove_dto_is_private() {}

/// ```compile_fail
/// use microinfer_generation_api::error::GenerationError;
/// ```
#[doc(hidden)]
pub fn _prove_error_is_private() {}

/// ```compile_fail
/// use microinfer_generation_api::traits::TextCompleter;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}

/// ```compile_fail
/// use microinfer_generation_api::vo::CompletionParams;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}
