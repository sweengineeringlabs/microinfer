use crate::builder::GeneratorBuilder;
use crate::traits::TextCompleter;

/// Domain service contract for text generation.
pub trait GeneratorSvc: Send + Sync {
    /// Create a builder seeded with a [`TextCompleter`] capability.
    fn builder<C: TextCompleter>(text_completer: C) -> impl GeneratorBuilder<TextCompleter = C>;
}
