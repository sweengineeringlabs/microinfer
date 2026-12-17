use anyhow::Result;
use microinfer_serve_spi::{Model, ModelBackendLoader, ModelSpec};
use llmmodel_model::OptProfile;

use crate::llamacpp::vo::LlamaCppBackendLoader;

impl ModelBackendLoader for LlamaCppBackendLoader {
    fn name(&self) -> &'static str {
        "llama_cpp"
    }

    fn load(
        &self,
        spec: &ModelSpec,
        profile: OptProfile,
        merged_toml: &str,
    ) -> Result<Box<dyn Model>> {
        self.load_model(spec, profile, merged_toml)
    }
}
