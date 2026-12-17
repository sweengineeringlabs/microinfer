use crate::{Model, TextCompleter};
use llmmodel_layers::PoolingStrategy;
use llmmodel_model::ModelResult;
use llmmodel_tokenizer::Tokenizer;

/// Wrapper around `Box<dyn Model>` implementing [`Model`] locally.
pub struct BoxedModel(Box<dyn Model>);

impl BoxedModel {
    /// Wrap a boxed [`Model`] implementation.
    pub fn new(inner: Box<dyn Model>) -> Self {
        Self(inner)
    }
}

impl Model for BoxedModel {
    fn model_id(&self) -> &str {
        self.0.model_id()
    }

    fn open_text_completer(&self) -> Box<dyn TextCompleter + '_> {
        self.0.open_text_completer()
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        self.0.tokenizer()
    }

    fn embed(&self, token_ids: &[u32], strategy: PoolingStrategy) -> ModelResult<Vec<f32>> {
        self.0.embed(token_ids, strategy)
    }
}
