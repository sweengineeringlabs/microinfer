//! # microinfer-model-api
//!
//! Pure domain contract for loaded inference models: defines [`InferenceModel`],
//! [`ModelSvc`], [`ModelBuilder`], [`ModelError`], [`ModelCompletionConfig`],
//! [`PoolingMode`], and request/response DTOs.

mod builder;
mod dto;
mod error;
mod traits;
mod vo;

pub use builder::{BuilderError, ModelBuilder};
pub use dto::{
    CompleteInferenceModelRequest, CompleteInferenceModelResponse,
    CompleteStreamInferenceModelRequest, CompleteStreamInferenceModelResponse,
    CompleteTurnMultimodalStreamInferenceModelRequest,
    CompleteTurnMultimodalStreamInferenceModelResponse, CompleteTurnStreamInferenceModelRequest,
    CompleteTurnStreamInferenceModelResponse, DecodeInferenceModelRequest,
    DecodeInferenceModelResponse, EmbedInferenceModelRequest, EmbedInferenceModelResponse,
    EncodeInferenceModelRequest, EncodeInferenceModelResponse, ModelIdInferenceModelRequest,
    ModelIdInferenceModelResponse,
};
pub use error::ModelError;
pub use traits::{InferenceModel, ModelSvc};
pub use vo::{ModelCompletionConfig, PoolingMode};

/// ```compile_fail
/// use microinfer_model_api::builder::ModelBuilder;
/// ```
#[doc(hidden)]
pub fn _prove_builder_is_private() {}

/// ```compile_fail
/// use microinfer_model_api::dto::EncodeInferenceModelRequest;
/// ```
#[doc(hidden)]
pub fn _prove_dto_is_private() {}

/// ```compile_fail
/// use microinfer_model_api::error::ModelError;
/// ```
#[doc(hidden)]
pub fn _prove_error_is_private() {}

/// ```compile_fail
/// use microinfer_model_api::traits::InferenceModel;
/// ```
#[doc(hidden)]
pub fn _prove_traits_is_private() {}

/// ```compile_fail
/// use microinfer_model_api::vo::PoolingMode;
/// ```
#[doc(hidden)]
pub fn _prove_vo_is_private() {}

