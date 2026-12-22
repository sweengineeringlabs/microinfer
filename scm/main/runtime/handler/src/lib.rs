//! ```compile_fail,E0603
//! use microinfer_runtime_handler::runtime_handler::*;
//! ```
//! Stateless dispatch handler for `runtime`.

mod runtime_handler;

pub use runtime_handler::RuntimeHandler;
