/// Origin format of model weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSourceKind {
    /// SafeTensors directory or HuggingFace Hub repository.
    Safetensors,
    /// Single GGUF file.
    Gguf,
}
