use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, CompletionParams, GenerationError, GeneratorBuilder,
    GeneratorSvc, TextCompleter,
};

struct DummyCompleter(&'static str);

impl TextCompleter for DummyCompleter {
    fn complete(
        &self,
        req: CompleteTextCompleterRequest<'_>,
    ) -> Result<CompleteTextCompleterResponse, GenerationError> {
        Ok(CompleteTextCompleterResponse::new(format!(
            "{}:{}",
            self.0,
            req.prompt()
        )))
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

struct DummySvc;
impl GeneratorSvc for DummySvc {
    fn builder<C: TextCompleter + 'static>(text_completer: C) -> impl GeneratorBuilder {
        DummyBuilder(text_completer)
    }
}

struct DummyBuilder<C: TextCompleter>(C);
impl<C: TextCompleter> GeneratorBuilder for DummyBuilder<C> {
    fn build(self) -> impl TextCompleter {
        self.0
    }
}

#[test]
fn test_build_happy() {
    let built = DummySvc::builder(DummyCompleter("ok")).build();
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let resp = built
        .complete(CompleteTextCompleterRequest::new("hi", &params))
        .unwrap();
    assert_eq!(resp.text(), "ok:hi");
}

#[test]
fn test_build_error() {
    struct FailCompleter;
    impl TextCompleter for FailCompleter {
        fn complete(
            &self,
            _req: CompleteTextCompleterRequest<'_>,
        ) -> Result<CompleteTextCompleterResponse, GenerationError> {
            Err(GenerationError::Generation("boom".into()))
        }
        fn complete_stream(
            &self,
            _req: CompleteStreamTextCompleterRequest<'_>,
        ) -> Result<CompleteStreamTextCompleterResponse, GenerationError> {
            Err(GenerationError::Generation("boom".into()))
        }
        fn complete_turn_stream(
            &self,
            _req: CompleteTurnStreamTextCompleterRequest<'_>,
        ) -> Result<CompleteTurnStreamTextCompleterResponse, GenerationError> {
            Err(GenerationError::Generation("boom".into()))
        }
        fn complete_turn_multimodal_stream(
            &self,
            _req: CompleteTurnMultimodalStreamTextCompleterRequest<'_>,
        ) -> Result<CompleteTurnMultimodalStreamTextCompleterResponse, GenerationError> {
            Err(GenerationError::Generation("boom".into()))
        }
    }
    let built = DummySvc::builder(FailCompleter).build();
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    assert!(built.complete(CompleteTextCompleterRequest::new("hi", &params)).is_err());
}

#[test]
fn test_build_edge() {
    let built = DummySvc::builder(DummyCompleter("edge")).build();
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    let resp = built
        .complete(CompleteTextCompleterRequest::new("", &params))
        .unwrap();
    assert_eq!(resp.text(), "edge:");
}
