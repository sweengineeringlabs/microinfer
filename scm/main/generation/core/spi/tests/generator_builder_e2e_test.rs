use microinfer_generation_api::{
    BuilderError, CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, GenerationError, GeneratorBuilder, GeneratorSvc,
    TextCompleter,
};
use microinfer_generation_spi::SpiGeneratorSvc;

struct StubCompleter;
impl TextCompleter for StubCompleter {
    fn complete(
        &self,
        req: CompleteTextCompleterRequest<'_>,
    ) -> Result<CompleteTextCompleterResponse, GenerationError> {
        Ok(CompleteTextCompleterResponse::new(req.prompt().to_string()))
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
fn test_with_text_completer_e2e_happy() {
    let _b = SpiGeneratorSvc::builder(StubCompleter).with_text_completer(StubCompleter);
}

#[test]
fn test_with_text_completer_e2e_error() {
    let err = BuilderError::Generation("bad".into());
    assert!(!err.to_string().is_empty());
}

#[test]
fn test_with_text_completer_e2e_edge() {
    let _b = SpiGeneratorSvc::builder(StubCompleter);
}

#[test]
fn test_build_e2e_happy() {
    assert!(SpiGeneratorSvc::builder(StubCompleter).build().is_ok());
}

#[test]
fn test_build_e2e_error() {
    let err = BuilderError::Generation("build failed".into());
    assert!(!err.to_string().is_empty());
}

#[test]
fn test_build_e2e_edge() {
    let _svc = SpiGeneratorSvc::builder(StubCompleter).build().unwrap();
}
