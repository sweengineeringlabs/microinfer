//! # microinfer-throttle-spi
//!
//! Standard [`Throttle`](microinfer_throttle_api::Throttle) implementation backed by `tokio::sync::Semaphore`.
//!
//! ```compile_fail,E0603
//! use microinfer_throttle_spi::spi::SpiThrottle;
//! ```
//!
//! ```compile_fail,E0603
//! use microinfer_throttle_spi::spi::svc::SpiThrottleSvc;
//! ```

mod spi;

pub use spi::{SpiThrottle, SpiThrottleSvc};
