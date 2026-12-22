//! # microinfer-generation-spi
//!
//! Core SPI implementation for text generation (`SpiTextCompleter`, `SpiGeneratorSvc`, `Generator`).
//!
//! ```compile_fail,E0603
//! use microinfer_generation_spi::spi::SpiTextCompleter;
//! ```
//! ```compile_fail,E0603
//! use microinfer_generation_spi::spi::svc::SpiGeneratorSvc;
//! ```
//! ```compile_fail,E0603
//! use microinfer_generation_spi::vo::Generator;
//! ```

mod spi;
mod vo;

pub use spi::{SpiGeneratorSvc, SpiTextCompleter};
pub use vo::{Generator, SamplingBuffer};
