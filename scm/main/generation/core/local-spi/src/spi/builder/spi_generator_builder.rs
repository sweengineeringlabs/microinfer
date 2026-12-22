use microinfer_generation_api::{GeneratorBuilder, TextCompleter};

/// SPI [`GeneratorBuilder`] implementation.
pub struct SpiGeneratorBuilder<C: TextCompleter>(C);

impl<C: TextCompleter> From<C> for SpiGeneratorBuilder<C> {
    fn from(text_completer: C) -> Self {
        Self(text_completer)
    }
}

impl<C: TextCompleter> GeneratorBuilder for SpiGeneratorBuilder<C> {
    fn build(self) -> impl TextCompleter {
        self.0
    }
}
