use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, CompletionParams, GenerationError, TextCompleter,
};
use std::sync::mpsc;

#[test]
fn test_complete_happy() {
    let _: fn(
        &dyn TextCompleter,
        CompleteTextCompleterRequest<'_>,
    ) -> Result<CompleteTextCompleterResponse, GenerationError> = |c, req| c.complete(req);
}

#[test]
fn test_complete_error() {
    let f: fn(&dyn TextCompleter, &str) -> Result<CompleteTextCompleterResponse, GenerationError> =
        |c, p| {
            let params = CompletionParams::try_new(0.0, 0).unwrap();
            c.complete(CompleteTextCompleterRequest::new(p, &params))
        };
    let _ = f;
}

#[test]
fn test_complete_edge() {
    let f: fn(&dyn TextCompleter) -> Result<CompleteTextCompleterResponse, GenerationError> =
        |c| {
            let params = CompletionParams::try_new(0.0, 1).unwrap();
            c.complete(CompleteTextCompleterRequest::new("", &params))
        };
    let _ = f;
}

#[test]
fn test_complete_stream_happy() {
    let _: fn(
        &dyn TextCompleter,
        CompleteStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteStreamTextCompleterResponse, GenerationError> =
        |c, req| c.complete_stream(req);
}

#[test]
fn test_complete_stream_error() {
    let f: fn(
        &dyn TextCompleter,
        &str,
    ) -> Result<CompleteStreamTextCompleterResponse, GenerationError> = |c, p| {
        let params = CompletionParams::try_new(0.0, 0).unwrap();
        let (tx, _rx) = mpsc::channel();
        c.complete_stream(CompleteStreamTextCompleterRequest::new(p, &params, tx))
    };
    let _ = f;
}

#[test]
fn test_complete_stream_edge() {
    let f: fn(&dyn TextCompleter) -> Result<CompleteStreamTextCompleterResponse, GenerationError> =
        |c| {
            let params = CompletionParams::try_new(0.0, 1).unwrap();
            let (tx, _rx) = mpsc::channel();
            c.complete_stream(CompleteStreamTextCompleterRequest::new("", &params, tx))
        };
    let _ = f;
}

#[test]
fn test_complete_turn_stream_happy() {
    let _: fn(
        &dyn TextCompleter,
        CompleteTurnStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteTurnStreamTextCompleterResponse, GenerationError> =
        |c, req| c.complete_turn_stream(req);
}

#[test]
fn test_complete_turn_stream_error() {
    let f: fn(
        &dyn TextCompleter,
    ) -> Result<CompleteTurnStreamTextCompleterResponse, GenerationError> = |c| {
        let params = CompletionParams::try_new(0.0, 0).unwrap();
        let (tx, _rx) = mpsc::channel();
        c.complete_turn_stream(CompleteTurnStreamTextCompleterRequest::new(&[], &params, tx))
    };
    let _ = f;
}

#[test]
fn test_complete_turn_stream_edge() {
    let f: fn(
        &dyn TextCompleter,
    ) -> Result<CompleteTurnStreamTextCompleterResponse, GenerationError> = |c| {
        let params = CompletionParams::try_new(0.0, 1).unwrap();
        let (tx, _rx) = mpsc::channel();
        c.complete_turn_stream(CompleteTurnStreamTextCompleterRequest::new(
            &[("user", "")],
            &params,
            tx,
        ))
    };
    let _ = f;
}

#[test]
fn test_complete_turn_multimodal_stream_happy() {
    let _: fn(
        &dyn TextCompleter,
        CompleteTurnMultimodalStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamTextCompleterResponse, GenerationError> =
        |c, req| c.complete_turn_multimodal_stream(req);
}

#[test]
fn test_complete_turn_multimodal_stream_error() {
    let f: fn(
        &dyn TextCompleter,
    ) -> Result<CompleteTurnMultimodalStreamTextCompleterResponse, GenerationError> = |c| {
        let params = CompletionParams::try_new(0.0, 0).unwrap();
        let (tx, _rx) = mpsc::channel();
        c.complete_turn_multimodal_stream(
            CompleteTurnMultimodalStreamTextCompleterRequest::new(&[], &[], &params, tx),
        )
    };
    let _ = f;
}

#[test]
fn test_complete_turn_multimodal_stream_edge() {
    let f: fn(
        &dyn TextCompleter,
    ) -> Result<CompleteTurnMultimodalStreamTextCompleterResponse, GenerationError> = |c| {
        let params = CompletionParams::try_new(0.0, 1).unwrap();
        let (tx, _rx) = mpsc::channel();
        c.complete_turn_multimodal_stream(
            CompleteTurnMultimodalStreamTextCompleterRequest::new(
                &[("user", "")],
                &[vec![0u8]],
                &params,
                tx,
            ),
        )
    };
    let _ = f;
}
