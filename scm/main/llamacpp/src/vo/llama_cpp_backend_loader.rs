use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result};
use inference_backend_api::{Model, ModelSpec};
use llama_cpp_2::llama_backend::LlamaBackend;
use llmmodel_model::OptProfile;

use super::llama_cpp_model::LlamaCppModel;

/// Loads GGUF models via `llama-cpp-2`.
#[derive(Default)]
pub struct LlamaCppBackendLoader {
    backend: OnceLock<Arc<LlamaBackend>>,
}

impl LlamaCppBackendLoader {
    pub fn load_model(
        &self,
        spec: &ModelSpec,
        profile: OptProfile,
        merged_toml: &str,
    ) -> Result<Box<dyn Model>> {
        let backend = match self.backend.get() {
            Some(b) => Arc::clone(b),
            None => {
                let initialized = Arc::new(
                    LlamaBackend::init().context("llama_backend_init failed")?,
                );
                let _ = self.backend.set(Arc::clone(&initialized));
                self.backend
                    .get()
                    .map(Arc::clone)
                    .unwrap_or(initialized)
            }
        };
        LlamaCppModel::load(backend, spec, profile, merged_toml)
    }
}
