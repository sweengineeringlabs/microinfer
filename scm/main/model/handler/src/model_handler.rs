use anyhow::Result;
use llmmodel_model::OptProfile;
use microinfer_model_api::{BuilderError, InferenceModel, ModelBuilder, ModelSvc};
use microinfer_model_spi::{
    ModelSourceKind, ModelSourceSpec, NativeRustModelLoader, SpiInferenceModel, SpiModelSvc,
};

/// Entry point for loading [`InferenceModel`] instances and assembling [`ModelSvc`].
pub struct ModelHandler;

impl ModelHandler {
    /// Load a native Rust [`InferenceModel`] from SafeTensors or GGUF.
    pub fn load_native(
        source: ModelSourceKind,
        id: Option<&str>,
        path: Option<&str>,
        profile: OptProfile,
        merged_toml: &str,
    ) -> Result<impl InferenceModel> {
        let spec = ModelSourceSpec::new(source, id, path);
        let loaded = NativeRustModelLoader::load(&spec, profile, merged_toml)?;
        Ok(SpiInferenceModel::from(loaded))
    }

    /// Assemble a [`ModelSvc`] from an [`InferenceModel`].
    pub fn build_service<M: InferenceModel>(model: M) -> Result<impl ModelSvc, BuilderError> {
        SpiModelSvc::builder(model).build()
    }
}
