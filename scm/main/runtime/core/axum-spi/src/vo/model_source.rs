use serde::Deserialize;

/// Where the model weights come from.
#[derive(Debug, Deserialize, Default, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ModelSource {
    #[default]
    Safetensors,
    Gguf,
}


