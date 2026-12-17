use std::sync::mpsc;

use microinfer_serve_api::model::{
    CompleteInferenceModelRequest, CompleteInferenceModelResponse,
    CompleteStreamInferenceModelRequest, CompleteStreamInferenceModelResponse,
    CompleteTurnMultimodalStreamInferenceModelRequest,
    CompleteTurnMultimodalStreamInferenceModelResponse, CompleteTurnStreamInferenceModelRequest,
    CompleteTurnStreamInferenceModelResponse, DecodeInferenceModelRequest,
    DecodeInferenceModelResponse, EmbedInferenceModelRequest, EmbedInferenceModelResponse,
    EncodeInferenceModelRequest, EncodeInferenceModelResponse, InferenceModel,
    ModelCompletionConfig, ModelError, ModelIdInferenceModelRequest,
    ModelIdInferenceModelResponse, PoolingMode,
};

struct MockModel {
    fail: bool,
}

impl InferenceModel for MockModel {
    fn model_id(
        &self,
        _req: ModelIdInferenceModelRequest,
    ) -> Result<ModelIdInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("unavailable".into()));
        }
        Ok(ModelIdInferenceModelResponse::new("mock-model".into()))
    }

    fn encode(
        &self,
        req: EncodeInferenceModelRequest<'_>,
    ) -> Result<EncodeInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Tokenizer("encode failed".into()));
        }
        Ok(EncodeInferenceModelResponse::new(
            req.text().bytes().map(u32::from).collect(),
        ))
    }

    fn decode(
        &self,
        req: DecodeInferenceModelRequest<'_>,
    ) -> Result<DecodeInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Tokenizer("decode failed".into()));
        }
        let s = req
            .tokens()
            .iter()
            .filter_map(|&b| u8::try_from(b).ok())
            .map(char::from)
            .collect();
        Ok(DecodeInferenceModelResponse::new(s))
    }

    fn embed(
        &self,
        req: EmbedInferenceModelRequest<'_>,
    ) -> Result<EmbedInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("embed failed".into()));
        }
        let scale = match req.pooling() {
            PoolingMode::Mean => 1.0,
            PoolingMode::Cls => 2.0,
        };
        Ok(EmbedInferenceModelResponse::new(vec![
            req.token_ids().len() as f32 * scale,
        ]))
    }

    fn complete(
        &self,
        req: CompleteInferenceModelRequest<'_>,
    ) -> Result<CompleteInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("complete failed".into()));
        }
        Ok(CompleteInferenceModelResponse::new(format!(
            "reply:{}",
            req.prompt()
        )))
    }

    fn complete_stream(
        &self,
        req: CompleteStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteStreamInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("stream failed".into()));
        }
        let _ = req.token_tx().send(1);
        Ok(CompleteStreamInferenceModelResponse::new(
            req.prompt().to_string(),
        ))
    }

    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnStreamInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("turn stream failed".into()));
        }
        let _ = req.token_tx().send(2);
        Ok(CompleteTurnStreamInferenceModelResponse::new(
            req.messages().len().to_string(),
        ))
    }

    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("mm stream failed".into()));
        }
        let _ = req.token_tx().send(3);
        Ok(CompleteTurnMultimodalStreamInferenceModelResponse::new(
            format!("{}:{}", req.messages().len(), req.images().len()),
        ))
    }
}

#[test]
fn test_model_id_happy() {
    let m = MockModel { fail: false };
    assert_eq!(
        m.model_id(ModelIdInferenceModelRequest::new()).unwrap().id(),
        "mock-model"
    );
}

#[test]
fn test_model_id_error() {
    let m = MockModel { fail: true };
    assert!(m.model_id(ModelIdInferenceModelRequest::new()).is_err());
}

#[test]
fn test_model_id_edge() {
    let m = MockModel { fail: false };
    let r = m.model_id(ModelIdInferenceModelRequest::default()).unwrap();
    assert!(!r.id().is_empty());
}

#[test]
fn test_encode_happy() {
    let m = MockModel { fail: false };
    let r = m.encode(EncodeInferenceModelRequest::new("ab")).unwrap();
    assert_eq!(r.tokens(), &[97, 98]);
}

#[test]
fn test_encode_error() {
    let m = MockModel { fail: true };
    assert!(m.encode(EncodeInferenceModelRequest::new("ab")).is_err());
}

#[test]
fn test_encode_edge() {
    let m = MockModel { fail: false };
    let r = m.encode(EncodeInferenceModelRequest::new("")).unwrap();
    assert!(r.tokens().is_empty());
}

#[test]
fn test_decode_happy() {
    let m = MockModel { fail: false };
    let r = m.decode(DecodeInferenceModelRequest::new(&[97, 98])).unwrap();
    assert_eq!(r.text(), "ab");
}

#[test]
fn test_decode_error() {
    let m = MockModel { fail: true };
    assert!(m.decode(DecodeInferenceModelRequest::new(&[97])).is_err());
}

#[test]
fn test_decode_edge() {
    let m = MockModel { fail: false };
    let r = m.decode(DecodeInferenceModelRequest::new(&[])).unwrap();
    assert!(r.text().is_empty());
}

#[test]
fn test_embed_happy() {
    let m = MockModel { fail: false };
    let r = m
        .embed(EmbedInferenceModelRequest::new(&[1, 2], PoolingMode::Mean))
        .unwrap();
    assert_eq!(r.embedding(), &[2.0]);
}

#[test]
fn test_embed_error() {
    let m = MockModel { fail: true };
    assert!(
        m.embed(EmbedInferenceModelRequest::new(&[1], PoolingMode::Cls))
            .is_err()
    );
}

#[test]
fn test_embed_edge() {
    let m = MockModel { fail: false };
    let r = m
        .embed(EmbedInferenceModelRequest::new(&[], PoolingMode::Cls))
        .unwrap();
    assert_eq!(r.embedding(), &[0.0]);
}

#[test]
fn test_complete_happy() {
    let m = MockModel { fail: false };
    let p = ModelCompletionConfig::default();
    let r = m.complete(CompleteInferenceModelRequest::new("hi", p)).unwrap();
    assert_eq!(r.text(), "reply:hi");
}

#[test]
fn test_complete_error() {
    let m = MockModel { fail: true };
    let p = ModelCompletionConfig::default();
    assert!(m.complete(CompleteInferenceModelRequest::new("hi", p)).is_err());
}

#[test]
fn test_complete_edge() {
    let m = MockModel { fail: false };
    let p = ModelCompletionConfig::default();
    let r = m.complete(CompleteInferenceModelRequest::new("", p)).unwrap();
    assert_eq!(r.text(), "reply:");
}

#[test]
fn test_complete_stream_happy() {
    let m = MockModel { fail: false };
    let p = ModelCompletionConfig::default();
    let (tx, rx) = mpsc::channel();
    let r = m
        .complete_stream(CompleteStreamInferenceModelRequest::new("hi", p, tx))
        .unwrap();
    assert_eq!(r.text(), "hi");
    assert_eq!(rx.recv().unwrap(), 1);
}

#[test]
fn test_complete_stream_error() {
    let m = MockModel { fail: true };
    let p = ModelCompletionConfig::default();
    let (tx, _rx) = mpsc::channel();
    assert!(
        m.complete_stream(CompleteStreamInferenceModelRequest::new("hi", p, tx))
            .is_err()
    );
}

#[test]
fn test_complete_stream_edge() {
    let m = MockModel { fail: false };
    let p = ModelCompletionConfig::default();
    let (tx, rx) = mpsc::channel();
    drop(rx);
    let r = m
        .complete_stream(CompleteStreamInferenceModelRequest::new("", p, tx))
        .unwrap();
    assert!(r.text().is_empty());
}

#[test]
fn test_complete_turn_stream_happy() {
    let m = MockModel { fail: false };
    let p = ModelCompletionConfig::default();
    let (tx, rx) = mpsc::channel();
    let msgs = [("user", "hi")];
    let r = m
        .complete_turn_stream(CompleteTurnStreamInferenceModelRequest::new(&msgs, p, tx))
        .unwrap();
    assert_eq!(r.text(), "1");
    assert_eq!(rx.recv().unwrap(), 2);
}

#[test]
fn test_complete_turn_stream_error() {
    let m = MockModel { fail: true };
    let p = ModelCompletionConfig::default();
    let (tx, _rx) = mpsc::channel();
    let msgs = [("user", "hi")];
    assert!(
        m.complete_turn_stream(CompleteTurnStreamInferenceModelRequest::new(&msgs, p, tx))
            .is_err()
    );
}

#[test]
fn test_complete_turn_stream_edge() {
    let m = MockModel { fail: false };
    let p = ModelCompletionConfig::default();
    let (tx, _rx) = mpsc::channel();
    let r = m
        .complete_turn_stream(CompleteTurnStreamInferenceModelRequest::new(&[], p, tx))
        .unwrap();
    assert_eq!(r.text(), "0");
}

#[test]
fn test_complete_turn_multimodal_stream_happy() {
    let m = MockModel { fail: false };
    let p = ModelCompletionConfig::default();
    let (tx, rx) = mpsc::channel();
    let msgs = [("user", "see")];
    let imgs: [&[u8]; 1] = [&[1, 2, 3]];
    let r = m
        .complete_turn_multimodal_stream(
            CompleteTurnMultimodalStreamInferenceModelRequest::new(&msgs, &imgs, p, tx),
        )
        .unwrap();
    assert_eq!(r.text(), "1:1");
    assert_eq!(rx.recv().unwrap(), 3);
}

#[test]
fn test_complete_turn_multimodal_stream_error() {
    let m = MockModel { fail: true };
    let p = ModelCompletionConfig::default();
    let (tx, _rx) = mpsc::channel();
    assert!(
        m.complete_turn_multimodal_stream(
            CompleteTurnMultimodalStreamInferenceModelRequest::new(&[], &[], p, tx),
        )
        .is_err()
    );
}

#[test]
fn test_complete_turn_multimodal_stream_edge() {
    let m = MockModel { fail: false };
    let p = ModelCompletionConfig::default();
    let (tx, _rx) = mpsc::channel();
    let r = m
        .complete_turn_multimodal_stream(
            CompleteTurnMultimodalStreamInferenceModelRequest::new(&[], &[], p, tx),
        )
        .unwrap();
    assert_eq!(r.text(), "0:0");
}
