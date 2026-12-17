//! ```compile_fail
//! use microinfer_serve_api::server::dto::ServeInferenceServerRequest;
//! ```
//! ```compile_fail
//! use microinfer_serve_api::server::error::ServerError;
//! ```
//! ```compile_fail
//! use microinfer_serve_api::server::traits::InferenceServer;
//! ```

mod dto;
mod error;
mod traits;

pub use dto::{ServeInferenceServerRequest, ServeInferenceServerResponse};
pub use error::ServerError;
pub use traits::InferenceServer;
