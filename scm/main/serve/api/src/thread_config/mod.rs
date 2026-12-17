//! ```compile_fail
//! use microinfer_serve_api::thread_config::error::ThreadConfigError;
//! ```
//! ```compile_fail
//! use microinfer_serve_api::thread_config::traits::ThreadConfig;
//! ```

mod error;
mod traits;

pub use error::ThreadConfigError;
pub use traits::ThreadConfig;
