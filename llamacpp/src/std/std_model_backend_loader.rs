use anyhow::Result;
use inference_backend_api::{Model, ModelBackendLoader, ModelSpec};
use llmmodel_model::OptProfile;

use crate::vo::LlamaCppBackendLoader;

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
