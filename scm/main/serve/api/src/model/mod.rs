//! ```compile_fail
//! use microinfer_serve_api::model::dto::EncodeInferenceModelRequest;
//! ```
//! ```compile_fail
//! use microinfer_serve_api::model::error::ModelError;
//! ```
//! ```compile_fail
//! use microinfer_serve_api::model::traits::InferenceModel;
//! ```
//! ```compile_fail
//! use microinfer_serve_api::model::vo::PoolingMode;
//! ```

mod dto;
mod error;
mod traits;
mod vo;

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
pub use traits::InferenceModel;
pub use vo::{ModelCompletionConfig, PoolingMode};
