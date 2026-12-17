//! # microinfer-generation-spi
//!
//! Core SPI implementation for text generation (`SpiTextCompleter`, `SpiGeneratorSvc`).
//!
//! ```compile_fail,E0603
//! use microinfer_generation_spi::spi::SpiTextCompleter;
//! ```
//! ```compile_fail,E0603
//! use microinfer_generation_spi::spi::svc::SpiGeneratorSvc;
//! ```
//! ```compile_fail,E0603
//! use microinfer_generation_spi::vo::PrefixCacheSlot;
//! ```

mod spi;
mod vo;

pub use spi::{SpiGeneratorSvc, SpiTextCompleter};
pub use vo::PrefixCacheSlot;
