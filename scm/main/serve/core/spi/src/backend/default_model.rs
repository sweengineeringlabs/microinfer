use llmmodel_layers::PoolingStrategy;
use llmmodel_loader::LoadedModel;
use llmmodel_model::{LlmModel, ModelResult, OptProfile};
use llmmodel_tokenizer::{Tokenizer, TokenizerResult};
use microinfer_generation_api::TextCompleter;
use microinfer_generation_handler::GeneratorHandler;
use swe_ml_tensor::{DType, Tensor, f32_vec_to_bytes};

/// Default model instance: holds an LLM, tokenizer, and generation config.
pub struct DefaultModel {
    model: LlmModel,
    tokenizer: Box<dyn Tokenizer + Send + Sync>,
    model_id: String,
    chat_template: Option<String>,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    profile: OptProfile,
}

impl From<LoadedModel> for DefaultModel {
    fn from(l: LoadedModel) -> Self {
        let (model, tokenizer, model_id, chat_template, eos_token_id, bos_token_id, profile) =
            l.into_parts();
        Self {
            model,
            tokenizer,
            model_id,
            chat_template,
            eos_token_id,
            bos_token_id,
            profile,
        }
    }
}

impl Tokenizer for DefaultModel {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.tokenizer.encode(text)
    }

    fn decode(&self, tokens: &[u32]) -> TokenizerResult<String> {
        self.tokenizer.decode(tokens)
    }

    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }
}

impl DefaultModel {
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn open_text_completer(&self) -> Box<dyn TextCompleter + '_> {
        Box::new(GeneratorHandler::open_text_completer(
            &self.model,
            self,
            self.profile,
            self.eos_token_id,
            self.bos_token_id,
            self.chat_template.clone(),
        ))
    }

    pub fn tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.as_ref()
    }

    pub fn embed(&self, token_ids: &[u32], strategy: PoolingStrategy) -> ModelResult<Vec<f32>> {
        let seq_len = token_ids.len();
        let input_data: Vec<f32> = token_ids.iter().map(|&t| t as f32).collect();
        let input_tensor =
            Tensor::new(f32_vec_to_bytes(input_data), vec![1, seq_len], DType::F32);
        let out = self.model.embed(&input_tensor, strategy)?;
        Ok(out.iter().collect())
    }
}
