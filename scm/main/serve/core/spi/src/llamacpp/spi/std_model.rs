use microinfer_serve_spi::Model;
use microinfer_generation_api::TextCompleter;
use llmmodel_layers::PoolingStrategy;
use llmmodel_model::{ModelError, ModelResult};
use llmmodel_tokenizer::Tokenizer;

use crate::llamacpp::vo::LlamaCppModel;

impl Model for LlamaCppModel {
    fn model_id(&self) -> &str {
        self.model_id_str()
    }

    fn open_text_completer(&self) -> Box<dyn TextCompleter + '_> {
        self.open_completer()
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        self
    }

    fn embed(&self, _token_ids: &[u32], _strategy: PoolingStrategy) -> ModelResult<Vec<f32>> {
        Err(ModelError::Model(
            "embeddings are not supported by the llama_cpp backend; \
             configure backend = \"native_rust\" to serve /v1/embeddings"
                .into(),
        ))
    }
}
