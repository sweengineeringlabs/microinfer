use std::sync::mpsc;

use microinfer_generation_api::{
    CompleteStreamTextCompleterRequest, CompleteStreamTextCompleterResponse,
    CompleteTextCompleterRequest, CompleteTextCompleterResponse,
    CompleteTurnMultimodalStreamTextCompleterRequest,
    CompleteTurnMultimodalStreamTextCompleterResponse, CompleteTurnStreamTextCompleterRequest,
    CompleteTurnStreamTextCompleterResponse, CompletionParams, GenerationError, TextCompleter,
};

struct StubCompleter;
impl TextCompleter for StubCompleter {
    fn complete(
        &self,
        req: CompleteTextCompleterRequest<'_>,
    ) -> Result<CompleteTextCompleterResponse, GenerationError> {
        if req.params().max_tokens() == 0 {
            return Err(GenerationError::Generation("zero max_tokens".into()));
        }
        Ok(CompleteTextCompleterResponse::new(req.prompt().to_string()))
    }

    fn complete_stream(
        &self,
        req: CompleteStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteStreamTextCompleterResponse, GenerationError> {
        if req.params().max_tokens() == 0 {
            return Err(GenerationError::Generation("zero max_tokens".into()));
        }
        let _ = req.token_tx().send(1);
        Ok(CompleteStreamTextCompleterResponse::new(
            req.prompt().to_string(),
        ))
    }

    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteTurnStreamTextCompleterResponse, GenerationError> {
        if req.messages().is_empty() {
            return Err(GenerationError::Generation("empty messages".into()));
        }
        let _ = req.token_tx().send(2);
        Ok(CompleteTurnStreamTextCompleterResponse::new(
            req.messages()[0].1.to_string(),
        ))
    }

    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamTextCompleterRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamTextCompleterResponse, GenerationError> {
        if req.messages().is_empty() {
            return Err(GenerationError::Generation("empty messages".into()));
        }
        let _ = req.token_tx().send(req.images().len() as u32);
        Ok(CompleteTurnMultimodalStreamTextCompleterResponse::new(
            req.messages()[0].1.to_string(),
        ))
    }
}

#[test]
fn test_complete_happy() {
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let resp = StubCompleter
        .complete(CompleteTextCompleterRequest::new("hello", &params))
        .unwrap();
    assert_eq!(resp.text(), "hello");
}

#[test]
fn test_complete_error() {
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    assert!(
        StubCompleter
            .complete(CompleteTextCompleterRequest::new("hello", &params))
            .is_err()
    );
}

#[test]
fn test_complete_edge() {
    let params = CompletionParams::try_new(0.0, 1).unwrap();
    let resp = StubCompleter
        .complete(CompleteTextCompleterRequest::new("", &params))
        .unwrap();
    assert_eq!(resp.text(), "");
}

#[test]
fn test_complete_stream_happy() {
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let (tx, rx) = mpsc::channel();
    let resp = StubCompleter
        .complete_stream(CompleteStreamTextCompleterRequest::new("hi", &params, tx))
        .unwrap();
    assert_eq!(resp.text(), "hi");
    assert_eq!(rx.recv().unwrap(), 1);
}

#[test]
fn test_complete_stream_error() {
    let params = CompletionParams::try_new(0.0, 0).unwrap();
    let (tx, _rx) = mpsc::channel();
    assert!(
        StubCompleter
            .complete_stream(CompleteStreamTextCompleterRequest::new("hi", &params, tx))
            .is_err()
    );
}

#[test]
fn test_complete_stream_edge() {
    let params = CompletionParams::try_new(0.0, 1).unwrap();
    let (tx, rx) = mpsc::channel();
    let resp = StubCompleter
        .complete_stream(CompleteStreamTextCompleterRequest::new("", &params, tx))
        .unwrap();
    assert!(resp.text().is_empty());
    assert_eq!(rx.try_recv().unwrap(), 1);
}

#[test]
fn test_complete_turn_stream_happy() {
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let (tx, rx) = mpsc::channel();
    let resp = StubCompleter
        .complete_turn_stream(CompleteTurnStreamTextCompleterRequest::new(
            &[("user", "ping")],
            &params,
            tx,
        ))
        .unwrap();
    assert_eq!(resp.text(), "ping");
    assert_eq!(rx.recv().unwrap(), 2);
}

#[test]
fn test_complete_turn_stream_error() {
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let (tx, _rx) = mpsc::channel();
    assert!(
        StubCompleter
            .complete_turn_stream(CompleteTurnStreamTextCompleterRequest::new(&[], &params, tx))
            .is_err()
    );
}

#[test]
fn test_complete_turn_stream_edge() {
    let params = CompletionParams::try_new(0.0, 1).unwrap();
    let (tx, _rx) = mpsc::channel();
    let resp = StubCompleter
        .complete_turn_stream(CompleteTurnStreamTextCompleterRequest::new(
            &[("user", "")],
            &params,
            tx,
        ))
        .unwrap();
    assert!(resp.text().is_empty());
}

#[test]
fn test_complete_turn_multimodal_stream_happy() {
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let (tx, rx) = mpsc::channel();
    let resp = StubCompleter
        .complete_turn_multimodal_stream(CompleteTurnMultimodalStreamTextCompleterRequest::new(
            &[("user", "see")],
            &[vec![1u8, 2u8]],
            &params,
            tx,
        ))
        .unwrap();
    assert_eq!(resp.text(), "see");
    assert_eq!(rx.recv().unwrap(), 1);
}

#[test]
fn test_complete_turn_multimodal_stream_error() {
    let params = CompletionParams::try_new(0.0, 4).unwrap();
    let (tx, _rx) = mpsc::channel();
    assert!(
        StubCompleter
            .complete_turn_multimodal_stream(
                CompleteTurnMultimodalStreamTextCompleterRequest::new(&[], &[], &params, tx)
            )
            .is_err()
    );
}

#[test]
fn test_complete_turn_multimodal_stream_edge() {
    let params = CompletionParams::try_new(0.0, 1).unwrap();
    let (tx, rx) = mpsc::channel();
    let resp = StubCompleter
        .complete_turn_multimodal_stream(CompleteTurnMultimodalStreamTextCompleterRequest::new(
            &[("user", "")],
            &[],
            &params,
            tx,
        ))
        .unwrap();
    assert!(resp.text().is_empty());
    assert_eq!(rx.recv().unwrap(), 0);
}
