//! # microinfer-thread-config-std
//!
//! Standard [`ThreadConfig`](microinfer_thread_config_api::ThreadConfig) implementation backed by `rayon`.
//!
//! ```compile_fail,E0603
//! use microinfer_thread_config_std::std::StdThreadConfig;
//! ```
//!
//! ```compile_fail,E0603
//! use microinfer_thread_config_std::std::svc::StdThreadConfigSvc;
//! ```

mod std;

pub use std::{StdThreadConfig, StdThreadConfigSvc};
