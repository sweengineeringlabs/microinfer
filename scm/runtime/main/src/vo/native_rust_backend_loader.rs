use std::path::PathBuf;

use anyhow::{Result, anyhow};

use llmmodel_loader::{DefaultLoader, LoadModel};
use llmmodel_model::OptProfile;

use inference_backend_api::{Model, ModelBackendLoader, ModelSource, ModelSpec};

use super::state::DefaultModel;

/// Native Rust backend loader. Dispatches on `[model].source` to the
/// SafeTensors or GGUF path of [`llmmodel_loader::DefaultLoader`],
/// then wraps the resulting `LoadedModel` into the daemon's
/// [`DefaultModel`] via `From`.
pub struct NativeRustBackendLoader;

impl ModelBackendLoader for NativeRustBackendLoader {
    fn name(&self) -> &'static str {
        "native_rust"
    }

    fn load(
        &self,
        spec: &ModelSpec,
        profile: OptProfile,
        merged_toml: &str,
    ) -> Result<Box<dyn Model>> {
        let loader = DefaultLoader::new();
        let loaded = match spec.source() {
            ModelSource::Safetensors => {
                let target = spec.path().or(spec.id()).ok_or_else(|| {
                    anyhow!("[model].source = \"safetensors\" requires [model].path or [model].id")
                })?;
                loader.load_safetensors(target, profile, merged_toml)?
            }
            ModelSource::Gguf => {
                let path_str = spec.path().ok_or_else(|| {
                    anyhow!("[model].source = \"gguf\" requires [model].path")
                })?;
                loader.load_gguf(&PathBuf::from(path_str), profile)?
            }
        };
        let default: DefaultModel = loaded.into();
        Ok(Box::new(default))
    }
}
