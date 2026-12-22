use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, CompletionParams, GenerationError, GeneratorBuilder,
    GeneratorSvc, TextCompleter,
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
fn test_builder_int_happy() {
    let built = SpiGeneratorSvc::builder(StubCompleter).build();
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let resp = built
        .complete(CompleteTextCompleterRequest::new("hello", &params))
        .unwrap();
    assert_eq!(resp.text(), "hello");
}

#[test]
fn test_builder_int_edge() {
    let built = SpiGeneratorSvc::builder(StubCompleter).build();
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    let resp = built
        .complete(CompleteTextCompleterRequest::new("", &params))
        .unwrap();
    assert!(resp.text().is_empty());
}
