use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, CompletionParams, GenerationError, GeneratorBuilder,
    GeneratorSvc, TextCompleter,
};

struct NoopSvc;
impl GeneratorSvc for NoopSvc {
    fn builder<C: TextCompleter + 'static>(text_completer: C) -> impl GeneratorBuilder {
        NoopBuilder(text_completer)
    }
}

struct NoopBuilder<C: TextCompleter>(C);
impl<C: TextCompleter> GeneratorBuilder for NoopBuilder<C> {
    fn build(self) -> impl TextCompleter {
        self.0
    }
}

struct NoopCompleter(usize);
impl TextCompleter for NoopCompleter {
    fn complete(
        &self,
        req: CompleteTextCompleterRequest<'_>,
    ) -> Result<CompleteTextCompleterResponse, GenerationError> {
        if req.prompt().is_empty() && self.0 == 0 {
            return Err(GenerationError::Generation("empty prompt".into()));
        }
        Ok(CompleteTextCompleterResponse::new(format!(
            "{}:{}",
            self.0,
            req.prompt()
        )))
    }

    fn complete_stream(
        &self,
        _req: CompleteStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteStreamTextCompleterResponse, GenerationError> {
        Ok(CompleteStreamTextCompleterResponse::new(String::new()))
    }

    fn complete_turn_stream(
        &self,
        _req: CompleteTurnStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteTurnStreamTextCompleterResponse, GenerationError> {
        Ok(CompleteTurnStreamTextCompleterResponse::new(String::new()))
    }

    fn complete_turn_multimodal_stream(
        &self,
        _req: CompleteTurnMultimodalStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamTextCompleterResponse, GenerationError> {
        Ok(CompleteTurnMultimodalStreamTextCompleterResponse::new(
            String::new(),
        ))
    }
}

#[test]
fn test_builder_happy() {
    let built = NoopSvc::builder(NoopCompleter(1)).build();
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    assert_eq!(
        built
            .complete(CompleteTextCompleterRequest::new("ok", &params))
            .unwrap()
            .text(),
        "1:ok"
    );
}

#[test]
fn test_builder_error() {
    let built = NoopSvc::builder(NoopCompleter(0)).build();
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    assert!(
        built
            .complete(CompleteTextCompleterRequest::new("", &params))
            .is_err()
    );
}

#[test]
fn test_builder_edge() {
    let built = NoopSvc::builder(NoopCompleter(9)).build();
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    assert_eq!(
        built
            .complete(CompleteTextCompleterRequest::new("", &params))
            .unwrap()
            .text(),
        "9:"
    );
}
