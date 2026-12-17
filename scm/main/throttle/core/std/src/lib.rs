//! # microinfer-throttle-std
//!
//! Standard [`Throttle`](microinfer_throttle_api::Throttle) implementation backed by `tokio::sync::Semaphore`.
//!
//! ```compile_fail,E0603
//! use microinfer_throttle_std::std::StdThrottle;
//! ```
//!
//! ```compile_fail,E0603
//! use microinfer_throttle_std::std::svc::StdThrottleSvc;
//! ```

mod std;

pub use std::{StdThrottle, StdThrottleSvc};
