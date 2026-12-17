//! ```compile_fail,E0603
//! use microinfer_runtime_api::backend::error::BackendError;
//! ```
//!
//! ```compile_fail,E0603
//! use microinfer_runtime_api::backend::traits::BackendSpec;
//! ```

mod error;
mod traits;

pub use error::BackendError;
pub use traits::BackendSpec;
