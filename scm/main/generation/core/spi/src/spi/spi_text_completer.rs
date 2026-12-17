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
use microinfer_generation_lib::{Generator, PrefixCacheEntry};

pub(crate) struct CompleterState<'a> {
    model: &'a (dyn LanguageModel + Sync + 'a),
    tokenizer: &'a (dyn Tokenizer + Sync + 'a),
    profile: OptProfile,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    chat_template: Option<String>,
    prefix_cache: Arc<Mutex<Option<PrefixCacheEntry>>>,
    generator: Option<Generator<'a, dyn LanguageModel + Sync + 'a, dyn Tokenizer + Sync + 'a>>,
}

impl<'a> CompleterState<'a> {
    fn generator(&mut self) -> &Generator<'a, dyn LanguageModel + Sync + 'a, dyn Tokenizer + Sync + 'a> {
        if self.generator.is_none() {
            let _ = self.profile;
            self.generator = Some(Generator::from_config(
                self.model,
                self.tokenizer,
                0.0,
                self.eos_token_id,
                self.bos_token_id,
                self.chat_template.take(),
                Some(self.model.max_sequence_length()),
                Some(Arc::clone(&self.prefix_cache)),
            ));
        }
        self.generator.as_ref().expect("initialized above")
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

impl<'a, M: LanguageModel + Sync, T: Tokenizer + Sync>
    From<(
        &'a M,
        &'a T,
        OptProfile,
        Option<u32>,
        Option<u32>,
        Option<String>,
        Arc<Mutex<Option<PrefixCacheEntry>>>,
    )> for SpiTextCompleter<'a>
{
    fn from(
        (model, tokenizer, profile, eos_token_id, bos_token_id, chat_template, prefix_cache): (
            &'a M,
            &'a T,
            OptProfile,
            Option<u32>,
            Option<u32>,
            Option<String>,
            Arc<Mutex<Option<PrefixCacheEntry>>>,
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
            prefix_cache,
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
