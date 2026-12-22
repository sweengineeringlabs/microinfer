use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, GenerationError, GeneratorBuilder, GeneratorSvc,
    TextCompleter,
};

/// Stateless dispatch handler for [`GeneratorSvc`].
pub struct GeneratorHandler;

impl GeneratorHandler {
    /// Generate a non-streaming completion through any [`GeneratorSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "generation", op = "complete"))]
    pub fn complete<S: GeneratorSvc, C: TextCompleter + 'static>(
        completer: C,
        req: CompleteTextCompleterRequest<'_>,
    ) -> Result<CompleteTextCompleterResponse, GenerationError> {
        let built = <S as GeneratorSvc>::builder(completer).build();
        let outcome = built.complete(req);
        match &outcome {
            Ok(resp) => tracing::debug!(
                domain = "generation",
                op = "complete",
                bytes = resp.text().len(),
                status = "ok"
            ),
            Err(err) => {
                tracing::error!(domain = "generation", op = "complete", error = %err, status = "err")
            }
        }
        outcome
    }

    /// Generate a streaming completion through any [`GeneratorSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "generation", op = "complete_stream"))]
    pub fn complete_stream<S: GeneratorSvc, C: TextCompleter + 'static>(
        completer: C,
        req: CompleteStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteStreamTextCompleterResponse, GenerationError> {
        let built = <S as GeneratorSvc>::builder(completer).build();
        let outcome = built.complete_stream(req);
        match &outcome {
            Ok(resp) => tracing::debug!(
                domain = "generation",
                op = "complete_stream",
                bytes = resp.text().len(),
                status = "ok"
            ),
            Err(err) => tracing::error!(
                domain = "generation",
                op = "complete_stream",
                error = %err,
                status = "err"
            ),
        }
        outcome
    }

    /// Generate a streaming chat turn through any [`GeneratorSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "generation", op = "complete_turn_stream"))]
    pub fn complete_turn_stream<S: GeneratorSvc, C: TextCompleter + 'static>(
        completer: C,
        req: CompleteTurnStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteTurnStreamTextCompleterResponse, GenerationError> {
        let built = <S as GeneratorSvc>::builder(completer).build();
        let outcome = built.complete_turn_stream(req);
        match &outcome {
            Ok(resp) => tracing::debug!(
                domain = "generation",
                op = "complete_turn_stream",
                bytes = resp.text().len(),
                status = "ok"
            ),
            Err(err) => tracing::error!(
                domain = "generation",
                op = "complete_turn_stream",
                error = %err,
                status = "err"
            ),
        }
        outcome
    }

    /// Generate a multimodal streaming chat turn through any [`GeneratorSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "generation", op = "complete_turn_multimodal_stream"))]
    pub fn complete_turn_multimodal_stream<S: GeneratorSvc, C: TextCompleter + 'static>(
        completer: C,
        req: CompleteTurnMultimodalStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamTextCompleterResponse, GenerationError> {
        let built = <S as GeneratorSvc>::builder(completer).build();
        let outcome = built.complete_turn_multimodal_stream(req);
        match &outcome {
            Ok(resp) => tracing::debug!(
                domain = "generation",
                op = "complete_turn_multimodal_stream",
                bytes = resp.text().len(),
                status = "ok"
            ),
            Err(err) => tracing::error!(
                domain = "generation",
                op = "complete_turn_multimodal_stream",
                error = %err,
                status = "err"
            ),
        }
        outcome
    }
}
