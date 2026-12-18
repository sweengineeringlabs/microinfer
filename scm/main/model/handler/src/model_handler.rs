use std::path::PathBuf;

use anyhow::{Result, anyhow};
use llmmodel_spi::loader::{DefaultLoader, LoadModel};
use llmmodel_spi::model::OptProfile;
use llmtensor_tensor_api::pool::PoolOps;
use llmtensor_tensor_handler::TensorHandler;
use microinfer_model_api::{BuilderError, InferenceModel, ModelBuilder, ModelSvc};
use microinfer_model_spi::{ModelSourceKind, ModelSourceSpec, SpiInferenceModel, SpiModelSvc};
use microinfer_prefix_cache_handler::PrefixCacheHandler;

struct DummyPool;
impl PoolOps for DummyPool {
    fn len(&self) -> usize { 0 }
    fn is_empty(&self) -> bool { true }
}

/// Entry point for loading [`InferenceModel`] instances and assembling [`ModelSvc`].
pub struct ModelHandler;

impl ModelHandler {
    /// Load a native Rust [`InferenceModel`] from SafeTensors or GGUF with a
    /// bounded prefix cache of `prefix_cache_capacity` slots.
    pub fn load_native_with_cache(
        source: ModelSourceKind,
        id: Option<&str>,
        path: Option<&str>,
        profile: OptProfile,
        merged_toml: &str,
        prefix_cache_capacity: usize,
    ) -> Result<impl InferenceModel + use<>> {
        let spec = ModelSourceSpec::new(source, id, path);
        let seed = TensorHandler::open(DummyPool)
            .map_err(|e| anyhow!("open tensor handler: {e}"))?;
        let loader = DefaultLoader::new(seed);
        let loaded = match spec.source() {
            ModelSourceKind::Safetensors => {
                let target = spec.path().or(spec.id()).ok_or_else(|| {
                    anyhow!("[model].source = \"safetensors\" requires [model].path or [model].id")
                })?;
                loader.load_safetensors(target, profile, merged_toml)?
            }
            ModelSourceKind::Gguf => {
                let path_str = spec.path().ok_or_else(|| {
                    anyhow!("[model].source = \"gguf\" requires [model].path")
                })?;
                loader.load_gguf(&PathBuf::from(path_str), profile)?
            }
        };
        let cache = PrefixCacheHandler::open_in_memory(prefix_cache_capacity);
        Ok(SpiInferenceModel::from((loaded.into_parts(), cache)))
    }

    /// Load a native Rust [`InferenceModel`] from SafeTensors or GGUF.
    pub fn load_native(
        source: ModelSourceKind,
        id: Option<&str>,
        path: Option<&str>,
        profile: OptProfile,
        merged_toml: &str,
    ) -> Result<impl InferenceModel + use<>> {
        Self::load_native_with_cache(source, id, path, profile, merged_toml, 1)
    }

    /// Assemble a [`ModelSvc`] from an [`InferenceModel`].
    pub fn build_service<M: InferenceModel>(model: M) -> Result<impl ModelSvc, BuilderError> {
        SpiModelSvc::builder(model).build()
    }
}
