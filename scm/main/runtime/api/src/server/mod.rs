//! ```compile_fail,E0603
//! use microinfer_runtime_api::server::dto::ServeInferenceServerRequest;
//! ```
//!
//! ```compile_fail,E0603
//! use microinfer_runtime_api::server::error::ServerError;
//! ```
//!
//! ```compile_fail,E0603
//! use microinfer_runtime_api::server::traits::InferenceServer;
//! ```

mod dto;
mod error;
mod traits;

pub use dto::{ServeInferenceServerRequest, ServeInferenceServerResponse};
pub use error::ServerError;
pub use traits::InferenceServer;
