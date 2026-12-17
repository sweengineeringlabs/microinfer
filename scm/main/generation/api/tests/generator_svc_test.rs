use microinfer_generation_api::{
    BuilderError, CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, GenerationError, GeneratorBuilder, GeneratorSvc,
    TextCompleter,
};

fn _assert_builder_contract<S: GeneratorSvc, C: TextCompleter>(
    completer: C,
) -> impl GeneratorBuilder<TextCompleter = C> {
    S::builder(completer)
}

#[test]
fn test_builder_happy() {
    let _: fn() -> Result<(), BuilderError> = || Ok(());
}

#[test]
fn test_builder_error() {
    let err = BuilderError::Generation("missing text_completer".into());
    assert!(!err.to_string().is_empty());
}

#[test]
fn test_builder_edge() {
    let _ = _assert_builder_contract::<NoopSvc, NoopCompleter>(NoopCompleter);
}

struct NoopSvc;
impl GeneratorSvc for NoopSvc {
    fn builder<C: TextCompleter>(text_completer: C) -> impl GeneratorBuilder<TextCompleter = C> {
        NoopBuilder(text_completer)
    }
}

struct NoopBuilder<C: TextCompleter>(C);
impl<C: TextCompleter> GeneratorBuilder for NoopBuilder<C> {
    type TextCompleter = C;
    type WithTextCompleter<D: TextCompleter> = NoopBuilder<D>;

    fn with_text_completer<D: TextCompleter>(
        self,
        text_completer: D,
    ) -> Self::WithTextCompleter<D> {
        NoopBuilder(text_completer)
    }

    fn build(self) -> Result<impl GeneratorSvc, BuilderError> {
        Ok(NoopSvc)
    }
}

struct NoopCompleter;
impl TextCompleter for NoopCompleter {
    fn complete(
        &self,
        _req: CompleteTextCompleterRequest<'_>,
    ) -> Result<CompleteTextCompleterResponse, GenerationError> {
        Ok(CompleteTextCompleterResponse::new(String::new()))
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
