use std::sync::Mutex;

use llmodel_model_api::{ModelEngine, OptProfile};
use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, GenerationError, GenerationResult, TextCompleter,
};
use microinfer_generation_lib::Generator;

use crate::vo::PrefixCacheSlot;

pub(crate) struct CompleterState<'a, M: ModelEngine + Sync> {
    engine: &'a M,
    vocab_size: usize,
    max_seq_len: usize,
    profile: OptProfile,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    chat_template: Option<String>,
    prefix_cache: Option<PrefixCacheSlot>,
    generator: Option<Generator<'a, M, PrefixCacheSlot>>,
}

impl<'a, M: ModelEngine + Sync> CompleterState<'a, M> {
    fn generator(&mut self) -> &Generator<'a, M, PrefixCacheSlot> {
        if self.generator.is_none() {
            let _ = self.profile;
            self.generator = Some(Generator::from_config(
                self.engine,
                self.vocab_size,
                self.max_seq_len,
                0.0,
                self.eos_token_id,
                self.bos_token_id,
                self.chat_template.take(),
                Some(self.max_seq_len),
                self.prefix_cache.clone(),
            ));
        }
        self.generator.as_ref().expect("initialized above")
    }
}

/// SPI [`TextCompleter`] backed by [`Generator`].
pub struct SpiTextCompleter<'a, M: ModelEngine + Sync>(Mutex<CompleterState<'a, M>>);

impl<'a, M: ModelEngine + Sync>
    From<(
        &'a M,
        usize,
        usize,
        OptProfile,
        Option<u32>,
        Option<u32>,
        Option<String>,
    )> for SpiTextCompleter<'a, M>
{
    fn from(
        (engine, vocab_size, max_seq_len, profile, eos_token_id, bos_token_id, chat_template): (
            &'a M,
            usize,
            usize,
            OptProfile,
            Option<u32>,
            Option<u32>,
            Option<String>,
        ),
    ) -> Self {
        Self(Mutex::new(CompleterState {
            engine,
            vocab_size,
            max_seq_len,
            profile,
            eos_token_id,
            bos_token_id,
            chat_template,
            prefix_cache: None,
            generator: None,
        }))
    }
}

impl<'a, M: ModelEngine + Sync>
    From<(
        &'a M,
        usize,
        usize,
        OptProfile,
        Option<u32>,
        Option<u32>,
        Option<String>,
        Option<PrefixCacheSlot>,
    )> for SpiTextCompleter<'a, M>
{
    fn from(
        (
            engine,
            vocab_size,
            max_seq_len,
            profile,
            eos_token_id,
            bos_token_id,
            chat_template,
            prefix_cache,
        ): (
            &'a M,
            usize,
            usize,
            OptProfile,
            Option<u32>,
            Option<u32>,
            Option<String>,
            Option<PrefixCacheSlot>,
        ),
    ) -> Self {
        Self(Mutex::new(CompleterState {
            engine,
            vocab_size,
            max_seq_len,
            profile,
            eos_token_id,
            bos_token_id,
            chat_template,
            prefix_cache,
            generator: None,
        }))
    }
}

impl<'a, M: ModelEngine + Sync> TextCompleter for SpiTextCompleter<'a, M> {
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
