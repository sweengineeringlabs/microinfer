//! Composition-root handler for `model`.
//!
//! ```compile_fail,E0603
//! use microinfer_model_handler::model_handler::ModelHandler;
//! ```

mod model_handler;

pub use model_handler::ModelHandler;
pub use microinfer_model_spi::ModelSourceKind;
