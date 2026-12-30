use std::path::PathBuf;

use llmodel_model_api::MmapStrategy;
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
    /// Memory-mapping strategy (`"page_cache"` default, or `"tmpfs"`).
    #[serde(default)]
    mmap_strategy: String,
    /// Optional staging directory when `mmap_strategy = "tmpfs"`.
    #[serde(default)]
    tmpfs_dir: Option<String>,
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
            mmap_strategy: String::new(),
            tmpfs_dir: None,
        }
    }

    /// Override the configured `mmap_strategy` (`"page_cache"` or `"tmpfs"`) and optional `tmpfs_dir`.
    pub fn with_mmap_strategy(
        mut self,
        mmap_strategy: impl Into<String>,
        tmpfs_dir: Option<String>,
    ) -> Self {
        self.mmap_strategy = mmap_strategy.into();
        self.tmpfs_dir = tmpfs_dir;
        self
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

    /// Configured [`MmapStrategy`] (`"page_cache"` default, or `"tmpfs"`).
    pub fn mmap_strategy(&self) -> MmapStrategy {
        match self.mmap_strategy.trim().to_ascii_lowercase().as_str() {
            "tmpfs" => match self.tmpfs_dir.as_deref() {
                Some(dir) if !dir.trim().is_empty() => MmapStrategy::tmpfs_in(PathBuf::from(dir)),
                _ => MmapStrategy::tmpfs(),
            },
            _ => MmapStrategy::page_cache(),
        }
    }
}


