//! Composition-root handler for `thread_config`.
//!
//! ```compile_fail,E0603
//! use microinfer_thread_config_handler::thread_config_handler::ThreadConfigHandler;
//! ```

mod thread_config_handler;

pub use thread_config_handler::ThreadConfigHandler;
