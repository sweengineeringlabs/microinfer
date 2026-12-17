use std::path::PathBuf;

use anyhow::{Result, anyhow};
use llmmodel_loader::{DefaultLoader, LoadModel, LoadedModel};
use llmmodel_model::OptProfile;

use super::{ModelSourceKind, ModelSourceSpec};

/// Native Rust model loader.
pub struct NativeRustModelLoader;

impl NativeRustModelLoader {
    /// Load a [`LoadedModel`] from SafeTensors or GGUF.
    pub fn load(
        spec: &ModelSourceSpec<'_>,
        profile: OptProfile,
        merged_toml: &str,
    ) -> Result<LoadedModel> {
        let loader = DefaultLoader::new();
        match spec.source() {
            ModelSourceKind::Safetensors => {
                let target = spec.path().or(spec.id()).ok_or_else(|| {
                    anyhow!("[model].source = \"safetensors\" requires [model].path or [model].id")
                })?;
                Ok(loader.load_safetensors(target, profile, merged_toml)?)
            }
            ModelSourceKind::Gguf => {
                let path_str = spec.path().ok_or_else(|| {
                    anyhow!("[model].source = \"gguf\" requires [model].path")
                })?;
                Ok(loader.load_gguf(&PathBuf::from(path_str), profile)?)
            }
        }
    }
}
