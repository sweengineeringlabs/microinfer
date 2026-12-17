use crate::generation::Generator;
use crate::{Model, SharedPrefixCache, TextCompleter};
use llmmodel_layers::PoolingStrategy;
use llmmodel_loader::LoadedModel;
use llmmodel_model::{LanguageModel, LlmModel, ModelResult, OptProfile};
use llmmodel_tokenizer::Tokenizer;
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
    prefix_cache: SharedPrefixCache,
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
            prefix_cache: std::sync::Arc::new(std::sync::Mutex::new(None)),
        }
    }
}

impl Model for DefaultModel {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn open_text_completer(&self) -> Box<dyn TextCompleter + '_> {
        let mut generator = Generator::new(&self.model, self.tokenizer.as_ref(), 0.0);
        generator = generator.with_optimization_profile(self.profile);

        if let Some(eos) = self.eos_token_id {
            generator = generator.with_eos_token(eos);
        }
        if let Some(bos) = self.bos_token_id {
            generator = generator.with_bos_token(bos);
        }
        if self.chat_template.is_some() {
            generator = generator.with_chat_template(self.chat_template.clone());
        }

        generator = generator.with_context_len(self.model.max_sequence_length());
        generator = generator.with_prefix_cache(std::sync::Arc::clone(&self.prefix_cache));

        Box::new(generator)
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.as_ref()
    }

    fn embed(&self, token_ids: &[u32], strategy: PoolingStrategy) -> ModelResult<Vec<f32>> {
        let seq_len = token_ids.len();
        let input_data: Vec<f32> = token_ids.iter().map(|&t| t as f32).collect();
        let input_tensor =
            Tensor::new(f32_vec_to_bytes(input_data), vec![1, seq_len], DType::F32);
        let out = self.model.embed(&input_tensor, strategy)?;
        Ok(out.iter().collect())
    }
}
