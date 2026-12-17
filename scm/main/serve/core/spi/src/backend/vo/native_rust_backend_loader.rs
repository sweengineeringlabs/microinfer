use std::path::PathBuf;

use anyhow::{Result, anyhow};

use llmmodel_loader::{DefaultLoader, LoadModel};
use llmmodel_model::OptProfile;

use crate::backend::default_model::DefaultModel;
use super::{ModelSource, ModelSpec};

/// Native Rust backend loader. Dispatches on `[model].source` to the
/// SafeTensors or GGUF path of [`llmmodel_loader::DefaultLoader`],
/// then wraps the resulting `LoadedModel` into [`DefaultModel`].
pub struct NativeRustBackendLoader;

impl NativeRustBackendLoader {
    pub fn load(
        spec: &ModelSpec,
        profile: OptProfile,
        merged_toml: &str,
    ) -> Result<DefaultModel> {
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
        Ok(loaded.into())
    }
}
