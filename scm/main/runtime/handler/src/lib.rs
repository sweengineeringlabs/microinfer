//! ```compile_fail,E0603
//! use microinfer_runtime_handler::runtime_handler::*;
//! ```
//! ```compile_fail,E0603
//! use microinfer_runtime_handler::ffi_handler::*;
//! ```
//! Composition-root handler for `infer` runtime startup.

mod ffi_handler;
mod runtime_handler;

pub use ffi_handler::FfiHandler;
pub use microinfer_runtime_spi::{LlmError, LlmHandle, LlmTokenCallback};
pub use runtime_handler::RuntimeHandler;


