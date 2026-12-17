//! ```compile_fail
//! use microinfer_serve_api::throttle::error::ThrottleError;
//! ```
//! ```compile_fail
//! use microinfer_serve_api::throttle::traits::Throttle;
//! ```

mod error;
mod traits;

pub use error::ThrottleError;
pub use traits::Throttle;
