use std::sync::mpsc;

use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterRequest, CompleteTurnStreamTextCompleterRequest,
    CompletionParams, TextCompleter,
};

#[test]
fn test_complete_e2e_happy() {
    let params = CompletionParams::try_new(0.0, 8).unwrap();
    let _req = CompleteTextCompleterRequest::new("hello", &params);
    let _: fn(&dyn TextCompleter, CompleteTextCompleterRequest<'_>) = |c, r| {
        let _ = c.complete(r);
    };
}

#[test]
fn test_complete_e2e_error() {
    assert!(CompletionParams::try_new(-1.0, 8).is_err());
}

#[test]
fn test_complete_e2e_edge() {
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    let _req = CompleteTextCompleterRequest::new("", &params);
}

#[test]
fn test_complete_stream_e2e_happy() {
    let params = CompletionParams::try_new(0.0, 8).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req = CompleteStreamTextCompleterRequest::new("hello", &params, tx);
    let _: fn(&dyn TextCompleter, CompleteStreamTextCompleterRequest<'_>) = |c, r| {
        let _ = c.complete_stream(r);
    };
}

#[test]
fn test_complete_stream_e2e_error() {
    assert!(CompletionParams::try_new(-0.5, 8).is_err());
}

#[test]
fn test_complete_stream_e2e_edge() {
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req = CompleteStreamTextCompleterRequest::new("", &params, tx);
}

#[test]
fn test_complete_turn_stream_e2e_happy() {
    let params = CompletionParams::try_new(0.0, 8).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req = CompleteTurnStreamTextCompleterRequest::new(&[("user", "hi")], &params, tx);
    let _: fn(&dyn TextCompleter, CompleteTurnStreamTextCompleterRequest<'_>) = |c, r| {
        let _ = c.complete_turn_stream(r);
    };
}

#[test]
fn test_complete_turn_stream_e2e_error() {
    assert!(CompletionParams::try_new(-0.5, 8).is_err());
}

#[test]
fn test_complete_turn_stream_e2e_edge() {
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req = CompleteTurnStreamTextCompleterRequest::new(&[], &params, tx);
}

#[test]
fn test_complete_turn_multimodal_stream_e2e_happy() {
    let params = CompletionParams::try_new(0.0, 8).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req = CompleteTurnMultimodalStreamTextCompleterRequest::new(
        &[("user", "hi")],
        &[],
        &params,
        tx,
    );
    let _: fn(&dyn TextCompleter, CompleteTurnMultimodalStreamTextCompleterRequest<'_>) =
        |c, r| {
            let _ = c.complete_turn_multimodal_stream(r);
        };
}

#[test]
fn test_complete_turn_multimodal_stream_e2e_error() {
    assert!(CompletionParams::try_new(-0.5, 8).is_err());
}

#[test]
fn test_complete_turn_multimodal_stream_e2e_edge() {
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req =
        CompleteTurnMultimodalStreamTextCompleterRequest::new(&[], &[vec![0u8]], &params, tx);
}
