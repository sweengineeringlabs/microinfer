//! # microinfer-thread-config-spi
//!
//! Standard [`ThreadConfig`](microinfer_thread_config_api::ThreadConfig) implementation backed by `rayon`.
//!
//! ```compile_fail,E0603
//! use microinfer_thread_config_spi::spi::SpiThreadConfig;
//! ```
//!
//! ```compile_fail,E0603
//! use microinfer_thread_config_spi::spi::svc::SpiThreadConfigSvc;
//! ```

mod spi;

pub use spi::{SpiThreadConfig, SpiThreadConfigSvc};
