//! ```compile_fail,E0603
//! use inference_runtime_handler::runtime_handler::*;
//! ```
//! Composition-root handler for `infer` runtime startup.

mod runtime_handler;

pub use runtime_handler::RuntimeHandler;
