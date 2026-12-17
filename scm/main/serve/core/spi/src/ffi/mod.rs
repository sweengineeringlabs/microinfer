//! ```compile_fail
//! use microinfer_serve_spi::ffi::vo::LlmHandle;
//! ```

mod llm_handle;
mod vo;

pub use llm_handle::LlmHandle;
pub use vo::*;
