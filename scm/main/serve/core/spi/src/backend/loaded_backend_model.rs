use anyhow::{Result, bail};
use llmmodel_layers::PoolingStrategy;
use llmmodel_model::{ModelResult, OptProfile};
use llmmodel_tokenizer::Tokenizer;
use microinfer_generation_api::TextCompleter;

use super::default_model::DefaultModel;
use super::native_rust_backend_loader::NativeRustBackendLoader;
use super::vo::{ModelBackend, ModelSpec};

/// Loaded model instance ready for inference.
pub enum LoadedBackendModel {
    Native(DefaultModel),
    #[cfg(feature = "backend-llama-cpp")]
    LlamaCpp(crate::llamacpp::LlamaCppModel),
}

impl LoadedBackendModel {
    /// Load a model from `spec`, `profile`, and `merged_toml`.
    pub fn load(spec: &ModelSpec, profile: OptProfile, merged_toml: &str) -> Result<Self> {
        match spec.backend() {
            ModelBackend::NativeRust => {
                tracing::info!("Model backend: native_rust");
                Ok(Self::Native(NativeRustBackendLoader::load(
                    spec,
                    profile,
                    merged_toml,
                )?))
            }
            #[cfg(feature = "backend-llama-cpp")]
            ModelBackend::LlamaCpp => {
                tracing::info!("Model backend: llama_cpp");
                Ok(Self::LlamaCpp(
                    crate::llamacpp::LlamaCppBackendLoader::default()
                        .load_model(spec, profile, merged_toml)?,
                ))
            }
            #[cfg(not(feature = "backend-llama-cpp"))]
            other => bail!(
                "[model].backend = {:?} is not registered — rebuild with the \
                 appropriate feature flag (e.g. --features backend-llama-cpp)",
                other
            ),
        }
    }

    pub fn model_id(&self) -> &str {
        match self {
            Self::Native(m) => m.model_id(),
            #[cfg(feature = "backend-llama-cpp")]
            Self::LlamaCpp(m) => m.model_id(),
        }
    }

    pub fn open_text_completer(&self) -> Box<dyn TextCompleter + '_> {
        match self {
            Self::Native(m) => m.open_text_completer(),
            #[cfg(feature = "backend-llama-cpp")]
            Self::LlamaCpp(m) => m.open_completer(),
        }
    }

    pub fn tokenizer(&self) -> &dyn Tokenizer {
        match self {
            Self::Native(m) => m.tokenizer(),
            #[cfg(feature = "backend-llama-cpp")]
            Self::LlamaCpp(m) => m.tokenizer(),
        }
    }

    pub fn embed(&self, token_ids: &[u32], strategy: PoolingStrategy) -> ModelResult<Vec<f32>> {
        match self {
            Self::Native(m) => m.embed(token_ids, strategy),
            #[cfg(feature = "backend-llama-cpp")]
            Self::LlamaCpp(m) => m.embed(token_ids, strategy),
        }
    }
}
