use serde::Deserialize;

use super::{ModelBackend, ModelSource};

/// Which model to load and from where.
#[derive(Debug, Deserialize, Default, PartialEq, Eq)]
pub struct ModelSpec {
    #[serde(default)]
    backend: String,
    #[serde(default)]
    source: String,
    /// HuggingFace repo ID (required when source = "safetensors").
    #[serde(default)]
    id: Option<String>,
    /// Local GGUF path (required when source = "gguf").
    #[serde(default)]
    path: Option<String>,
    /// Optional multimodal projector GGUF path (`mmproj`) for vision/audio models
    /// when `backend = "llama_cpp"`.
    #[serde(default)]
    mmproj_path: Option<String>,
}

impl ModelSpec {
    /// Construct a [`ModelSpec`] explicitly.
    pub fn new(
        backend: ModelBackend,
        source: ModelSource,
        id: Option<String>,
        path: Option<String>,
        mmproj_path: Option<String>,
    ) -> Self {
        Self {
            backend: match backend {
                ModelBackend::NativeRust => "native_rust".to_string(),
                ModelBackend::LlamaCpp => "llama_cpp".to_string(),
            },
            source: match source {
                ModelSource::Safetensors => "safetensors".to_string(),
                ModelSource::Gguf => "gguf".to_string(),
            },
            id,
            path,
            mmproj_path,
        }
    }

    /// Inference backend that executes the forward pass.
    pub fn backend(&self) -> ModelBackend {
        match self.backend.as_str() {
            "llama_cpp" | "llama.cpp" => ModelBackend::LlamaCpp,
            _ => ModelBackend::NativeRust,
        }
    }

    /// Model weights source format.
    pub fn source(&self) -> ModelSource {
        match self.source.as_str() {
            "gguf" => ModelSource::Gguf,
            _ => ModelSource::Safetensors,
        }
    }

    /// HuggingFace repo ID (when `source = "safetensors"`).
    pub fn id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    /// Local GGUF path (when `source = "gguf"`).
    pub fn path(&self) -> Option<&str> {
        self.path.as_deref()
    }

    /// Optional multimodal projector GGUF path (`mmproj`).
    pub fn mmproj_path(&self) -> Option<&str> {
        self.mmproj_path.as_deref()
    }
}


