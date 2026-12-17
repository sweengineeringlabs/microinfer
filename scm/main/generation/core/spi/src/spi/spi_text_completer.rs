use std::sync::{Arc, Mutex};

use llmmodel_model::{LanguageModel, OptProfile};
use llmmodel_tokenizer::Tokenizer;
use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, GenerationError, GenerationResult, TextCompleter,
};

use super::{Generator, PrefixCacheEntry};

pub(crate) struct CompleterState<'a> {
    model: &'a (dyn LanguageModel + Sync),
    tokenizer: &'a (dyn Tokenizer + Sync),
    profile: OptProfile,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    chat_template: Option<String>,
    prefix_cache: Arc<Mutex<Option<PrefixCacheEntry>>>,
    generator: Option<Generator<'a>>,
}

impl<'a> CompleterState<'a> {
    fn generator_mut(&mut self) -> &mut Generator<'a> {
        if self.generator.is_none() {
            let mut g = Generator::new(self.model, self.tokenizer, 0.0)
                .with_optimization_profile(self.profile)
                .with_context_len(self.model.max_sequence_length())
                .with_prefix_cache(Arc::clone(&self.prefix_cache));
            if let Some(eos) = self.eos_token_id {
                g = g.with_eos_token(eos);
            }
            if let Some(bos) = self.bos_token_id {
                g = g.with_bos_token(bos);
            }
            if self.chat_template.is_some() {
                g = g.with_chat_template(self.chat_template.take());
            }
            self.generator = Some(g);
        }
        self.generator.as_mut().expect("initialized above")
    }
}

/// SPI [`TextCompleter`] backed by [`Generator`].
pub struct SpiTextCompleter<'a>(Mutex<CompleterState<'a>>);

impl<'a, M: LanguageModel + Sync, T: Tokenizer + Sync>
    From<(
        &'a M,
        &'a T,
        OptProfile,
        Option<u32>,
        Option<u32>,
        Option<String>,
    )> for SpiTextCompleter<'a>
{
    fn from(
        (model, tokenizer, profile, eos_token_id, bos_token_id, chat_template): (
            &'a M,
            &'a T,
            OptProfile,
            Option<u32>,
            Option<u32>,
            Option<String>,
        ),
    ) -> Self {
        let model_dyn: &'a (dyn LanguageModel + Sync) = model;
        let tokenizer_dyn: &'a (dyn Tokenizer + Sync) = tokenizer;
        Self(Mutex::new(CompleterState {
            model: model_dyn,
            tokenizer: tokenizer_dyn,
            profile,
            eos_token_id,
            bos_token_id,
            chat_template,
            prefix_cache: Arc::new(Mutex::new(None)),
            generator: None,
        }))
    }
}

impl<'a> TextCompleter for SpiTextCompleter<'a> {
    fn complete(
        &self,
        req: CompleteTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteTextCompleterResponse> {
        let mut state = self.0.lock().map_err(|_| {
            GenerationError::Generation("SpiTextCompleter mutex poisoned".into())
        })?;
        let g = state.generator_mut();
        g.apply_params(req.params());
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
        let g = state.generator_mut();
        g.apply_params(req.params());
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
        let g = state.generator_mut();
        g.apply_params(req.params());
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
        let g = state.generator_mut();
        g.apply_params(req.params());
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
