use crate::builder::error::BuilderError;
use crate::traits::{GeneratorSvc, TextCompleter};

/// Builder contract for [`GeneratorSvc`].
///
/// ```compile_fail
/// use microinfer_generation_api::GeneratorBuilder;
/// fn bad<B: GeneratorBuilder>(b: B) {
///     let _ = b.with_text_completer(42u32);
/// }
/// ```
pub trait GeneratorBuilder: Sized {
    /// Installed [`TextCompleter`] slot type.
    type TextCompleter: TextCompleter;
    /// Type-changing builder state after attaching a [`TextCompleter`].
    type WithTextCompleter<C: TextCompleter>: GeneratorBuilder<TextCompleter = C>;

    /// Attach a [`TextCompleter`] capability.
    fn with_text_completer<C: TextCompleter>(self, text_completer: C) -> Self::WithTextCompleter<C>;

    /// Build the [`GeneratorSvc`].
    fn build(self) -> Result<impl GeneratorSvc, BuilderError>;
}
