use anyhow::Result;
use llmmodel_model::OptProfile;

use crate::backend::vo::ModelSpec;
use crate::backend::traits::Model;

/// Loads a model using a specific backend (native Rust, llama.cpp, ...).
pub trait ModelBackendLoader: Send + Sync {
    /// Human-readable backend name for startup logs.
    fn name(&self) -> &'static str;

    /// Construct the model.
    fn load(
        &self,
        spec: &ModelSpec,
        profile: OptProfile,
        merged_toml: &str,
    ) -> Result<Box<dyn Model>>;
}
