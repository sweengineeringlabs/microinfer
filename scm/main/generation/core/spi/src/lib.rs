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

mod spi;

pub use spi::{SpiGeneratorSvc, SpiTextCompleter};

#[cfg(test)]
#[ctor::ctor]
fn init_test_runtime() {
    spi::sampling_buffer::init_test_runtime();
}
