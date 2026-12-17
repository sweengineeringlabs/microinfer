use crate::llamacpp::LlamaCppTextCompleter;
use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, GenerationResult, TextCompleter,
};

impl TextCompleter for LlamaCppTextCompleter<'_> {
    fn complete(
        &self,
        req: CompleteTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteTextCompleterResponse> {
        Ok(CompleteTextCompleterResponse::new(
            self.run_decode(req.prompt(), true, req.params(), None)?,
        ))
    }

    fn complete_stream(
        &self,
        req: CompleteStreamTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteStreamTextCompleterResponse> {
        let tx = req.token_tx();
        let mut cb = |tok: u32| tx.send(tok).is_ok();
        Ok(CompleteStreamTextCompleterResponse::new(self.run_decode(
            req.prompt(),
            true,
            req.params(),
            Some(&mut cb),
        )?))
    }

    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteTurnStreamTextCompleterResponse> {
        let prompt = self.format_chat_prompt(req.messages())?;
        // apply_chat_template already includes BOS — pass false to avoid double-BOS.
        let tx = req.token_tx();
        let mut cb = |tok: u32| tx.send(tok).is_ok();
        Ok(CompleteTurnStreamTextCompleterResponse::new(
            self.run_decode(&prompt, false, req.params(), Some(&mut cb))?,
        ))
    }

    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamTextCompleterRequest<'_>,
    ) -> GenerationResult<CompleteTurnMultimodalStreamTextCompleterResponse> {
        let tx = req.token_tx();
        let mut cb = |tok: u32| tx.send(tok).is_ok();
        Ok(CompleteTurnMultimodalStreamTextCompleterResponse::new(
            self.run_multimodal_decode(
                req.messages(),
                req.images(),
                req.params(),
                Some(&mut cb),
            )?,
        ))
    }
}
