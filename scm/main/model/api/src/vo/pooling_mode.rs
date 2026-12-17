/// Pooling strategy for embedding generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingMode {
    /// Mean pooling over all token hidden states.
    Mean,
    /// CLS token pooling.
    Cls,
}

