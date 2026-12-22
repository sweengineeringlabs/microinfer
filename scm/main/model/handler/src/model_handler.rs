use std::path::PathBuf;

use anyhow::{Result, anyhow};
use llmodel_model_api::{
    LoadModelModelEngineRequest, ModelEngine, ModelEngineBuilder, ModelEngineSvc, ModelSource,
    OptProfile, RegisterWorkloadModelEngineRequest,
};
use llmodel_model_cpu_spi::SpiModelEngineSvc;
use llmodel_model_handler::ModelEngineHandler;
use synchronous_workload_pattern::{WorkloadExecutor, WorkloadExecutorBuilder, WorkloadExecutorSvc};
use synchronous_workload_rayon_spi::SpiWorkloadExecutorSvc;
use microinfer_model_api::InferenceModel;
use microinfer_model_spi::{ModelSourceKind, ModelSourceSpec, SpiInferenceModel};
use microinfer_prefix_cache_handler::PrefixCacheHandler;

/// Entry point for loading [`InferenceModel`] instances.
pub struct ModelHandler;

impl ModelHandler {
    /// Load a native Rust [`InferenceModel`] from SafeTensors or GGUF with a
    /// bounded prefix cache and a caller-supplied [`WorkloadExecutor`].
    pub fn load_native_with_cache_and_workload<W: WorkloadExecutor + 'static>(
        source: ModelSourceKind,
        id: Option<&str>,
        path: Option<&str>,
        profile: OptProfile,
        merged_toml: &str,
        prefix_cache_capacity: usize,
        workload: W,
    ) -> Result<impl InferenceModel + use<W>> {
        let spec = ModelSourceSpec::new(source, id, path);
        let model_source = match spec.source() {
            ModelSourceKind::Safetensors => {
                let target = spec.path().or(spec.id()).ok_or_else(|| {
                    anyhow!("[model].source = \"safetensors\" requires [model].path or [model].id")
                })?;
                ModelSource::Safetensors {
                    target: target.to_string(),
                    quantization_toml: merged_toml.to_string(),
                }
            }
            ModelSourceKind::Gguf => {
                let path_str = spec.path().ok_or_else(|| {
                    anyhow!("[model].source = \"gguf\" requires [model].path")
                })?;
                ModelSource::Gguf {
                    path: PathBuf::from(path_str),
                }
            }
        };
        let engine = SpiModelEngineSvc::builder().build();
        ModelEngineHandler::register_workload(
            &engine,
            RegisterWorkloadModelEngineRequest::new(workload),
        )
        .map_err(|e| anyhow!("{e}"))?;
        let loaded = engine
            .load_model(LoadModelModelEngineRequest::new(model_source, profile))
            .map_err(|e| anyhow!("{e}"))?;
        let summary = loaded.summary();
        let parts = (
            engine,
            summary.model_id().to_string(),
            summary.vocab_size(),
            summary.max_seq_len(),
            summary.chat_template().map(str::to_string),
            summary.eos_token_id(),
            summary.bos_token_id(),
            profile,
        );
        let cache = PrefixCacheHandler::open_in_memory(prefix_cache_capacity);
        Ok(SpiInferenceModel::from((parts, cache)))
    }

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
        let exec = SpiWorkloadExecutorSvc::builder(SpiWorkloadExecutorSvc).build();
        Self::load_native_with_cache_and_workload(
            source,
            id,
            path,
            profile,
            merged_toml,
            prefix_cache_capacity,
            exec,
        )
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
}
