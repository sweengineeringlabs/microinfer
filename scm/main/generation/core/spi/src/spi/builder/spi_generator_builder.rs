use microinfer_generation_api::{BuilderError, GeneratorBuilder, GeneratorSvc, TextCompleter};

use super::super::svc::SpiGeneratorSvc;

/// SPI [`GeneratorBuilder`] implementation.
pub struct SpiGeneratorBuilder<C: TextCompleter>(C);

impl<C: TextCompleter> From<C> for SpiGeneratorBuilder<C> {
    fn from(text_completer: C) -> Self {
        Self(text_completer)
    }
}

impl<C: TextCompleter> GeneratorBuilder for SpiGeneratorBuilder<C> {
    type TextCompleter = C;
    type WithTextCompleter<D: TextCompleter> = SpiGeneratorBuilder<D>;

    fn with_text_completer<D: TextCompleter>(
        self,
        text_completer: D,
    ) -> Self::WithTextCompleter<D> {
        SpiGeneratorBuilder(text_completer)
    }

    fn build(self) -> Result<impl GeneratorSvc, BuilderError> {
        let _ = self.0;
        Ok(SpiGeneratorSvc)
    }
}
