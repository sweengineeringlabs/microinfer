//! Shared generation engine primitives and [`Generator`] loop for `generation`.
//!
//! ```compile_fail
//! use microinfer_generation_lib::vo::Generator;
//! ```

mod vo;

pub use vo::{Generator, PrefixCacheEntry, SamplingBuffer, SharedPrefixCache};
