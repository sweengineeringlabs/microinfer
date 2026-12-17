use serde::Deserialize;

/// Inference backend selection. Pairs with `ModelSource` to pick a loader
/// at daemon startup. Each variant has a registered `ModelBackendLoader`.
#[derive(Debug, Deserialize, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ModelBackend {
    /// Native Rust forward pass (llmmodel-model + llmmodel-layers).
    #[default]
    NativeRust,
    /// llama.cpp-backed forward pass. Requires the daemon to be built with
    /// the `backend-llama-cpp` cargo feature.
    #[serde(alias = "llama.cpp")]
    LlamaCpp,
}


