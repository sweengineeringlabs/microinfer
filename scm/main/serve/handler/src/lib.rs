//! ```compile_fail,E0603
//! use microinfer_serve_handler::runtime_handler::*;
//! ```
//! Composition-root handler for `infer` runtime startup.

mod runtime_handler;

pub use runtime_handler::RuntimeHandler;
