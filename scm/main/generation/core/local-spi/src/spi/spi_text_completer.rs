use std::sync::Mutex;

use llmtensor_tensor_api::tensor_ops::TensorOps;
use llmodel_llmodel_lib::model::{LanguageModel, OptProfile};
use llmodel_llmodel_lib::tokenizer::Tokenizer;
use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, GenerationError, GenerationResult, TextCompleter,
};
use microinfer_generation_lib::Generator;

use crate::vo::PrefixCacheSlot;

pub(crate) struct CompleterState<'a, Ten: TensorOps> {
    model: &'a (dyn LanguageModel<Ten> + Sync + 'a),
    tokenizer: &'a (dyn Tokenizer + Sync + 'a),
    seed: Ten,
    profile: OptProfile,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    chat_template: Option<String>,
    prefix_cache: Option<PrefixCacheSlot<Ten>>,
    generator: Option<Generator<'a, Ten, dyn LanguageModel<Ten> + Sync + 'a, dyn Tokenizer + Sync + 'a, PrefixCacheSlot<Ten>>>,
}

impl<'a, Ten: TensorOps> CompleterState<'a, Ten> {
    fn generator(&mut self) -> &Generator<'a, Ten, dyn LanguageModel<Ten> + Sync + 'a, dyn Tokenizer + Sync + 'a, PrefixCacheSlot<Ten>> {
        if self.generator.is_none() {
            let _ = self.profile;
            self.generator = Some(Generator::from_config(
                self.model,
                self.tokenizer,
                self.seed.clone(),
                0.0,
                self.eos_token_id,
                self.bos_token_id,
                self.chat_template.take(),
                Some(self.model.max_sequence_length()),
                self.prefix_cache.clone(),
            ));
        }
        self.generator.as_ref().expect("initialized above")
    }
}

/// SPI [`TextCompleter`] backed by [`Generator`].
pub struct SpiTextCompleter<'a, Ten: TensorOps>(Mutex<CompleterState<'a, Ten>>);

impl<'a, Ten: TensorOps, M: LanguageModel<Ten> + Sync, T: Tokenizer + Sync>
    From<(
        &'a M,
        &'a T,
        Ten,
        OptProfile,
        Option<u32>,
        Option<u32>,
        Option<String>,
    )> for SpiTextCompleter<'a, Ten>
{
    fn from(
        (model, tokenizer, seed, profile, eos_token_id, bos_token_id, chat_template): (
            &'a M,
            &'a T,
            Ten,
            OptProfile,
            Option<u32>,
            Option<u32>,
            Option<String>,
        ),
    ) -> Self {
        let model_dyn: &'a (dyn LanguageModel<Ten> + Sync) = model;
        let tokenizer_dyn: &'a (dyn Tokenizer + Sync) = tokenizer;
        Self(Mutex::new(CompleterState {
            model: model_dyn,
            tokenizer: tokenizer_dyn,
            seed,
            profile,
            eos_token_id,
            bos_token_id,
            chat_template,
            prefix_cache: None,
            generator: None,
        }))
    }
}

impl<'a, Ten: TensorOps, M: LanguageModel<Ten> + Sync, T: Tokenizer + Sync>
    From<(
        &'a M,
        &'a T,
        Ten,
        OptProfile,
        Option<u32>,
        Option<u32>,
        Option<String>,
        Option<PrefixCacheSlot<Ten>>,
    )> for SpiTextCompleter<'a, Ten>
{
    fn from(
        (model, tokenizer, seed, profile, eos_token_id, bos_token_id, chat_template, prefix_cache): (
            &'a M,
            &'a T,
            Ten,
            OptProfile,
            Option<u32>,
            Option<u32>,
            Option<String>,
            Option<PrefixCacheSlot<Ten>>,
        ),
    ) -> Self {
        let model_dyn: &'a (dyn LanguageModel<Ten> + Sync) = model;
        let tokenizer_dyn: &'a (dyn Tokenizer + Sync) = tokenizer;
        Self(Mutex::new(CompleterState {
            model: model_dyn,
            tokenizer: tokenizer_dyn,
            seed,
            profile,
            eos_token_id,
            bos_token_id,
            chat_template,
            prefix_cache,
            generator: None,
        }))
    }
}

impl<'a, Ten: TensorOps> TextCompleter for SpiTextCompleter<'a, Ten> {
    fn complete(
        &self,
        req: CompleteTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteTextCompleterResponse> {
        let mut state = self.0.lock().map_err(|_| {
            GenerationError::Generation("SpiTextCompleter mutex poisoned".into())
        })?;
        let g = state.generator().configured(req.params());
        Ok(CompleteTextCompleterResponse::new(
            g.generate(req.prompt(), req.params().max_tokens())?,
        ))
    }

    fn complete_stream(
        &self,
        req: CompleteStreamTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteStreamTextCompleterResponse> {
        let mut state = self.0.lock().map_err(|_| {
            GenerationError::Generation("SpiTextCompleter mutex poisoned".into())
        })?;
        let g = state.generator().configured(req.params());
        let tx = req.token_tx();
        Ok(CompleteStreamTextCompleterResponse::new(g.generate_stream(
            req.prompt(),
            req.params().max_tokens(),
            |tok| tx.send(tok).is_ok(),
        )?))
    }

    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteTurnStreamTextCompleterResponse> {
        let mut state = self.0.lock().map_err(|_| {
            GenerationError::Generation("SpiTextCompleter mutex poisoned".into())
        })?;
        let g = state.generator().configured(req.params());
        let tx = req.token_tx();
        Ok(CompleteTurnStreamTextCompleterResponse::new(
            g.generate_turn_stream(req.messages(), req.params().max_tokens(), |tok| {
                tx.send(tok).is_ok()
            })?,
        ))
    }

    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteTurnMultimodalStreamTextCompleterResponse> {
        let mut state = self.0.lock().map_err(|_| {
            GenerationError::Generation("SpiTextCompleter mutex poisoned".into())
        })?;
        let g = state.generator().configured(req.params());
        let tx = req.token_tx();
        Ok(CompleteTurnMultimodalStreamTextCompleterResponse::new(
            g.generate_turn_multimodal_stream(
                req.messages(),
                req.images(),
                req.params().max_tokens(),
                |tok| tx.send(tok).is_ok(),
            )?,
        ))
    }
}
