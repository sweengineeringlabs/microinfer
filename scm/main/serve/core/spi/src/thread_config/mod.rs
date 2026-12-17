//! ```compile_fail
//! use microinfer_serve_spi::thread_config::vo::AutoThreadConfig;
//! ```
//! # inference-thread-config
//!
//! Thread-pool sizing and parallelism threshold configuration for inference workloads.

mod traits;
mod vo;

pub use traits::ThreadConfig;
pub use vo::AutoThreadConfig;