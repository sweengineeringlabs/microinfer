use std::sync::mpsc;

use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterRequest, CompleteTurnStreamTextCompleterRequest,
    CompletionParams, TextCompleter,
};

#[test]
fn test_complete_int_happy() {
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let _req = CompleteTextCompleterRequest::new("test", &params);
    let _: fn(&dyn TextCompleter, CompleteTextCompleterRequest<'_>) = |c, r| {
        let _ = c.complete(r);
    };
}

#[test]
fn test_complete_int_error() {
    assert!(CompletionParams::try_new(-1.0, 4).is_err());
}

#[test]
fn test_complete_int_edge() {
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    let _req = CompleteTextCompleterRequest::new("", &params);
}

#[test]
fn test_complete_stream_int_happy() {
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req = CompleteStreamTextCompleterRequest::new("test", &params, tx);
    let _: fn(&dyn TextCompleter, CompleteStreamTextCompleterRequest<'_>) = |c, r| {
        let _ = c.complete_stream(r);
    };
}

#[test]
fn test_complete_stream_int_error() {
    assert!(CompletionParams::try_new(-1.0, 4).is_err());
}

#[test]
fn test_complete_stream_int_edge() {
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req = CompleteStreamTextCompleterRequest::new("", &params, tx);
}

#[test]
fn test_complete_turn_stream_int_happy() {
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req = CompleteTurnStreamTextCompleterRequest::new(&[("user", "test")], &params, tx);
    let _: fn(&dyn TextCompleter, CompleteTurnStreamTextCompleterRequest<'_>) = |c, r| {
        let _ = c.complete_turn_stream(r);
    };
}

#[test]
fn test_complete_turn_stream_int_error() {
    assert!(CompletionParams::try_new(-1.0, 4).is_err());
}

#[test]
fn test_complete_turn_stream_int_edge() {
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req = CompleteTurnStreamTextCompleterRequest::new(&[], &params, tx);
}

#[test]
fn test_complete_turn_multimodal_stream_int_happy() {
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req = CompleteTurnMultimodalStreamTextCompleterRequest::new(
        &[("user", "test")],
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
fn test_complete_turn_multimodal_stream_int_error() {
    assert!(CompletionParams::try_new(-1.0, 4).is_err());
}

#[test]
fn test_complete_turn_multimodal_stream_int_edge() {
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    let (tx, _rx) = mpsc::channel();
    let _req =
        CompleteTurnMultimodalStreamTextCompleterRequest::new(&[], &[vec![0u8]], &params, tx);
}
