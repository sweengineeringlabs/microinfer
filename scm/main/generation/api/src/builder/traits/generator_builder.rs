use crate::traits::TextCompleter;

/// Builder contract for [`TextCompleter`].
pub trait GeneratorBuilder: Sized {
    /// Build the assembled [`TextCompleter`].
    fn build(self) -> impl TextCompleter;
}
