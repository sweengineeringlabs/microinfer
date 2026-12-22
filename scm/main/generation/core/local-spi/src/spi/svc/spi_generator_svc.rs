use microinfer_generation_api::{GeneratorBuilder, GeneratorSvc, TextCompleter};

use super::super::builder::SpiGeneratorBuilder;

/// SPI [`GeneratorSvc`] implementation.
pub struct SpiGeneratorSvc;

impl GeneratorSvc for SpiGeneratorSvc {
    fn builder<C: TextCompleter + 'static>(text_completer: C) -> impl GeneratorBuilder {
        SpiGeneratorBuilder::from(text_completer)
    }
}
