use microinfer_generation_api::{GeneratorBuilder, GeneratorSvc, TextCompleter};

use super::super::builder::SpiGeneratorBuilder;

/// SPI [`GeneratorSvc`] implementation.
pub struct SpiGeneratorSvc;

impl GeneratorSvc for SpiGeneratorSvc {
    fn builder<C: TextCompleter>(text_completer: C) -> impl GeneratorBuilder<TextCompleter = C> {
        SpiGeneratorBuilder::from(text_completer)
    }
}
