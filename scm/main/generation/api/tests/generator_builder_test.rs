use microinfer_generation_api::{
    BuilderError, CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, GenerationError, GeneratorBuilder, GeneratorSvc,
    TextCompleter,
};

fn _assert_with_text_completer_contract<B: GeneratorBuilder, C: TextCompleter>(
    b: B,
    c: C,
) -> B::WithTextCompleter<C> {
    b.with_text_completer(c)
}

fn _assert_build_contract<B: GeneratorBuilder>(
    b: B,
) -> Result<impl GeneratorSvc, BuilderError> {
    b.build()
}

struct DummyCompleter;

impl TextCompleter for DummyCompleter {
    fn complete(
        &self,
        req: CompleteTextCompleterRequest<'_>,
    ) -> Result<CompleteTextCompleterResponse, GenerationError> {
        Ok(CompleteTextCompleterResponse::new(req.prompt().to_string()))
    }

    fn complete_stream(
        &self,
        req: CompleteStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteStreamTextCompleterResponse, GenerationError> {
        Ok(CompleteStreamTextCompleterResponse::new(
            req.prompt().to_string(),
        ))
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
fn test_with_text_completer_happy() {
    let _: fn(DummyCompleter) = |_| {};
}

#[test]
fn test_with_text_completer_error() {
    let err = BuilderError::Generation("missing text_completer".into());
    assert!(!err.to_string().is_empty());
}

#[test]
fn test_with_text_completer_edge() {
    let _ = _assert_with_text_completer_contract::<DummyBuilder, DummyCompleter>;
}

#[test]
fn test_build_happy() {
    let _ = _assert_build_contract::<DummyBuilder>;
}

#[test]
fn test_build_error() {
    let b = DummyBuilder;
    assert!(b.build().is_err());
}

#[test]
fn test_build_edge() {
    let err = BuilderError::Generation("missing required capability: text_completer".into());
    assert_eq!(
        err.to_string(),
        "Generation error: missing required capability: text_completer"
    );
}

struct DummySvc;
impl GeneratorSvc for DummySvc {
    fn builder<C: TextCompleter>(text_completer: C) -> impl GeneratorBuilder<TextCompleter = C> {
        DummyBuilderWith(text_completer)
    }
}

struct DummyBuilder;
impl GeneratorBuilder for DummyBuilder {
    type TextCompleter = DummyCompleter;
    type WithTextCompleter<C: TextCompleter> = DummyBuilderWith<C>;

    fn with_text_completer<C: TextCompleter>(
        self,
        text_completer: C,
    ) -> Self::WithTextCompleter<C> {
        DummyBuilderWith(text_completer)
    }

    fn build(self) -> Result<impl GeneratorSvc, BuilderError> {
        Err::<DummySvc, _>(BuilderError::Generation("missing text_completer".into()))
    }
}

struct DummyBuilderWith<C>(C);
impl<C: TextCompleter> GeneratorBuilder for DummyBuilderWith<C> {
    type TextCompleter = C;
    type WithTextCompleter<D: TextCompleter> = DummyBuilderWith<D>;

    fn with_text_completer<D: TextCompleter>(
        self,
        text_completer: D,
    ) -> Self::WithTextCompleter<D> {
        DummyBuilderWith(text_completer)
    }

    fn build(self) -> Result<impl GeneratorSvc, BuilderError> {
        Ok(DummySvc)
    }
}
