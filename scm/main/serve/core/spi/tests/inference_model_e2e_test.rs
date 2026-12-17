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

struct E2eModel {
    fail: bool,
}

impl InferenceModel for E2eModel {
    fn model_id(
        &self,
        _req: ModelIdInferenceModelRequest,
    ) -> Result<ModelIdInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("unavailable".into()));
        }
        Ok(ModelIdInferenceModelResponse::new("e2e-model".into()))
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
        Ok(DecodeInferenceModelResponse::new(
            req.tokens()
                .iter()
                .filter_map(|&b| u8::try_from(b).ok())
                .map(char::from)
                .collect(),
        ))
    }

    fn embed(
        &self,
        req: EmbedInferenceModelRequest<'_>,
    ) -> Result<EmbedInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("embed failed".into()));
        }
        let s = match req.pooling() {
            PoolingMode::Mean => 1.0,
            PoolingMode::Cls => 2.0,
        };
        Ok(EmbedInferenceModelResponse::new(vec![
            req.token_ids().len() as f32 * s,
        ]))
    }

    fn complete(
        &self,
        req: CompleteInferenceModelRequest<'_>,
    ) -> Result<CompleteInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("complete failed".into()));
        }
        Ok(CompleteInferenceModelResponse::new(req.prompt().to_string()))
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
            return Err(ModelError::Execution("turn failed".into()));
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
            return Err(ModelError::Execution("mm failed".into()));
        }
        let _ = req.token_tx().send(3);
        Ok(CompleteTurnMultimodalStreamInferenceModelResponse::new(
            format!("{}:{}", req.messages().len(), req.images().len()),
        ))
    }
}

#[test]
fn test_model_id_e2e_happy() {
    assert_eq!(
        E2eModel { fail: false }
            .model_id(ModelIdInferenceModelRequest::new())
            .unwrap()
            .id(),
        "e2e-model"
    );
}

#[test]
fn test_model_id_e2e_error() {
    assert!(
        E2eModel { fail: true }
            .model_id(ModelIdInferenceModelRequest::new())
            .is_err()
    );
}

#[test]
fn test_model_id_e2e_edge() {
    assert!(
        !E2eModel { fail: false }
            .model_id(ModelIdInferenceModelRequest::default())
            .unwrap()
            .id()
            .is_empty()
    );
}

#[test]
fn test_encode_e2e_happy() {
    let r = E2eModel { fail: false }
        .encode(EncodeInferenceModelRequest::new("hi"))
        .unwrap();
    assert_eq!(r.tokens(), &[104, 105]);
}

#[test]
fn test_encode_e2e_error() {
    assert!(
        E2eModel { fail: true }
            .encode(EncodeInferenceModelRequest::new("hi"))
            .is_err()
    );
}

#[test]
fn test_encode_e2e_edge() {
    assert!(
        E2eModel { fail: false }
            .encode(EncodeInferenceModelRequest::new(""))
            .unwrap()
            .tokens()
            .is_empty()
    );
}

#[test]
fn test_decode_e2e_happy() {
    let r = E2eModel { fail: false }
        .decode(DecodeInferenceModelRequest::new(&[104, 105]))
        .unwrap();
    assert_eq!(r.text(), "hi");
}

#[test]
fn test_decode_e2e_error() {
    assert!(
        E2eModel { fail: true }
            .decode(DecodeInferenceModelRequest::new(&[104]))
            .is_err()
    );
}

#[test]
fn test_decode_e2e_edge() {
    assert!(
        E2eModel { fail: false }
            .decode(DecodeInferenceModelRequest::new(&[]))
            .unwrap()
            .text()
            .is_empty()
    );
}

#[test]
fn test_embed_e2e_happy() {
    let r = E2eModel { fail: false }
        .embed(EmbedInferenceModelRequest::new(&[1, 2], PoolingMode::Mean))
        .unwrap();
    assert_eq!(r.embedding(), &[2.0]);
}

#[test]
fn test_embed_e2e_error() {
    assert!(
        E2eModel { fail: true }
            .embed(EmbedInferenceModelRequest::new(&[1], PoolingMode::Cls))
            .is_err()
    );
}

#[test]
fn test_embed_e2e_edge() {
    let r = E2eModel { fail: false }
        .embed(EmbedInferenceModelRequest::new(&[], PoolingMode::Cls))
        .unwrap();
    assert_eq!(r.embedding(), &[0.0]);
}

#[test]
fn test_complete_e2e_happy() {
    let r = E2eModel { fail: false }
        .complete(CompleteInferenceModelRequest::new(
            "hi",
            ModelCompletionConfig::default(),
        ))
        .unwrap();
    assert_eq!(r.text(), "hi");
}

#[test]
fn test_complete_e2e_error() {
    assert!(
        E2eModel { fail: true }
            .complete(CompleteInferenceModelRequest::new(
                "hi",
                ModelCompletionConfig::default(),
            ))
            .is_err()
    );
}

#[test]
fn test_complete_e2e_edge() {
    let r = E2eModel { fail: false }
        .complete(CompleteInferenceModelRequest::new(
            "",
            ModelCompletionConfig::default(),
        ))
        .unwrap();
    assert!(r.text().is_empty());
}

#[test]
fn test_complete_stream_e2e_happy() {
    let (tx, rx) = mpsc::channel();
    let r = E2eModel { fail: false }
        .complete_stream(CompleteStreamInferenceModelRequest::new(
            "hi",
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert_eq!(r.text(), "hi");
    assert_eq!(rx.recv().unwrap(), 1);
}

#[test]
fn test_complete_stream_e2e_error() {
    let (tx, _rx) = mpsc::channel();
    assert!(
        E2eModel { fail: true }
            .complete_stream(CompleteStreamInferenceModelRequest::new(
                "hi",
                ModelCompletionConfig::default(),
                tx,
            ))
            .is_err()
    );
}

#[test]
fn test_complete_stream_e2e_edge() {
    let (tx, rx) = mpsc::channel();
    drop(rx);
    let r = E2eModel { fail: false }
        .complete_stream(CompleteStreamInferenceModelRequest::new(
            "",
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert!(r.text().is_empty());
}

#[test]
fn test_complete_turn_stream_e2e_happy() {
    let (tx, rx) = mpsc::channel();
    let msgs = [("user", "hi")];
    let r = E2eModel { fail: false }
        .complete_turn_stream(CompleteTurnStreamInferenceModelRequest::new(
            &msgs,
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert_eq!(r.text(), "1");
    assert_eq!(rx.recv().unwrap(), 2);
}

#[test]
fn test_complete_turn_stream_e2e_error() {
    let (tx, _rx) = mpsc::channel();
    assert!(
        E2eModel { fail: true }
            .complete_turn_stream(CompleteTurnStreamInferenceModelRequest::new(
                &[],
                ModelCompletionConfig::default(),
                tx,
            ))
            .is_err()
    );
}

#[test]
fn test_complete_turn_stream_e2e_edge() {
    let (tx, _rx) = mpsc::channel();
    let r = E2eModel { fail: false }
        .complete_turn_stream(CompleteTurnStreamInferenceModelRequest::new(
            &[],
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert_eq!(r.text(), "0");
}

#[test]
fn test_complete_turn_multimodal_stream_e2e_happy() {
    let (tx, rx) = mpsc::channel();
    let msgs = [("user", "see")];
    let imgs: [&[u8]; 1] = [&[1, 2]];
    let r = E2eModel { fail: false }
        .complete_turn_multimodal_stream(CompleteTurnMultimodalStreamInferenceModelRequest::new(
            &msgs,
            &imgs,
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert_eq!(r.text(), "1:1");
    assert_eq!(rx.recv().unwrap(), 3);
}

#[test]
fn test_complete_turn_multimodal_stream_e2e_error() {
    let (tx, _rx) = mpsc::channel();
    assert!(
        E2eModel { fail: true }
            .complete_turn_multimodal_stream(CompleteTurnMultimodalStreamInferenceModelRequest::new(
                &[],
                &[],
                ModelCompletionConfig::default(),
                tx,
            ))
            .is_err()
    );
}

#[test]
fn test_complete_turn_multimodal_stream_e2e_edge() {
    let (tx, _rx) = mpsc::channel();
    let r = E2eModel { fail: false }
        .complete_turn_multimodal_stream(CompleteTurnMultimodalStreamInferenceModelRequest::new(
            &[],
            &[],
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert_eq!(r.text(), "0:0");
}
