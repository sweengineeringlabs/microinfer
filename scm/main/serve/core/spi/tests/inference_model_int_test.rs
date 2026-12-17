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

struct IntModel {
    fail: bool,
}

impl InferenceModel for IntModel {
    fn model_id(
        &self,
        _req: ModelIdInferenceModelRequest,
    ) -> Result<ModelIdInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("unavailable".into()));
        }
        Ok(ModelIdInferenceModelResponse::new("int-model".into()))
    }

    fn encode(
        &self,
        _req: EncodeInferenceModelRequest<'_>,
    ) -> Result<EncodeInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Tokenizer("encode failed".into()));
        }
        Ok(EncodeInferenceModelResponse::new(vec![10, 20]))
    }

    fn decode(
        &self,
        _req: DecodeInferenceModelRequest<'_>,
    ) -> Result<DecodeInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Tokenizer("decode failed".into()));
        }
        Ok(DecodeInferenceModelResponse::new("decoded".into()))
    }

    fn embed(
        &self,
        req: EmbedInferenceModelRequest<'_>,
    ) -> Result<EmbedInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("embed failed".into()));
        }
        Ok(EmbedInferenceModelResponse::new(vec![
            req.token_ids().len() as f32,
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
            "int:{}",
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
        let _ = req.token_tx().send(7);
        Ok(CompleteStreamInferenceModelResponse::new("stream".into()))
    }

    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnStreamInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("turn failed".into()));
        }
        let _ = req.token_tx().send(8);
        Ok(CompleteTurnStreamInferenceModelResponse::new("turn".into()))
    }

    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamInferenceModelRequest<'_>,
    ) -> Result<CompleteTurnMultimodalStreamInferenceModelResponse, ModelError> {
        if self.fail {
            return Err(ModelError::Execution("mm failed".into()));
        }
        let _ = req.token_tx().send(9);
        Ok(CompleteTurnMultimodalStreamInferenceModelResponse::new(
            "mm".into(),
        ))
    }
}

#[test]
fn test_model_id_int_happy() {
    assert_eq!(
        IntModel { fail: false }
            .model_id(ModelIdInferenceModelRequest::new())
            .unwrap()
            .id(),
        "int-model"
    );
}

#[test]
fn test_model_id_int_error() {
    assert!(
        IntModel { fail: true }
            .model_id(ModelIdInferenceModelRequest::new())
            .is_err()
    );
}

#[test]
fn test_model_id_int_edge() {
    assert!(
        !IntModel { fail: false }
            .model_id(ModelIdInferenceModelRequest::default())
            .unwrap()
            .id()
            .is_empty()
    );
}

#[test]
fn test_encode_int_happy() {
    assert_eq!(
        IntModel { fail: false }
            .encode(EncodeInferenceModelRequest::new("hi"))
            .unwrap()
            .tokens(),
        &[10, 20]
    );
}

#[test]
fn test_encode_int_error() {
    assert!(
        IntModel { fail: true }
            .encode(EncodeInferenceModelRequest::new("hi"))
            .is_err()
    );
}

#[test]
fn test_encode_int_edge() {
    assert_eq!(
        IntModel { fail: false }
            .encode(EncodeInferenceModelRequest::new(""))
            .unwrap()
            .tokens(),
        &[10, 20]
    );
}

#[test]
fn test_decode_int_happy() {
    assert_eq!(
        IntModel { fail: false }
            .decode(DecodeInferenceModelRequest::new(&[10]))
            .unwrap()
            .text(),
        "decoded"
    );
}

#[test]
fn test_decode_int_error() {
    assert!(
        IntModel { fail: true }
            .decode(DecodeInferenceModelRequest::new(&[10]))
            .is_err()
    );
}

#[test]
fn test_decode_int_edge() {
    assert_eq!(
        IntModel { fail: false }
            .decode(DecodeInferenceModelRequest::new(&[]))
            .unwrap()
            .text(),
        "decoded"
    );
}

#[test]
fn test_embed_int_happy() {
    let r = IntModel { fail: false }
        .embed(EmbedInferenceModelRequest::new(&[10], PoolingMode::Cls))
        .unwrap();
    assert_eq!(r.embedding(), &[1.0]);
}

#[test]
fn test_embed_int_error() {
    assert!(
        IntModel { fail: true }
            .embed(EmbedInferenceModelRequest::new(&[10], PoolingMode::Mean))
            .is_err()
    );
}

#[test]
fn test_embed_int_edge() {
    let r = IntModel { fail: false }
        .embed(EmbedInferenceModelRequest::new(&[], PoolingMode::Mean))
        .unwrap();
    assert_eq!(r.embedding(), &[0.0]);
}

#[test]
fn test_complete_int_happy() {
    let r = IntModel { fail: false }
        .complete(CompleteInferenceModelRequest::new(
            "hi",
            ModelCompletionConfig::default(),
        ))
        .unwrap();
    assert_eq!(r.text(), "int:hi");
}

#[test]
fn test_complete_int_error() {
    assert!(
        IntModel { fail: true }
            .complete(CompleteInferenceModelRequest::new(
                "hi",
                ModelCompletionConfig::default(),
            ))
            .is_err()
    );
}

#[test]
fn test_complete_int_edge() {
    let r = IntModel { fail: false }
        .complete(CompleteInferenceModelRequest::new(
            "",
            ModelCompletionConfig::default(),
        ))
        .unwrap();
    assert_eq!(r.text(), "int:");
}

#[test]
fn test_complete_stream_int_happy() {
    let (tx, rx) = mpsc::channel();
    let r = IntModel { fail: false }
        .complete_stream(CompleteStreamInferenceModelRequest::new(
            "hi",
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert_eq!(r.text(), "stream");
    assert_eq!(rx.recv().unwrap(), 7);
}

#[test]
fn test_complete_stream_int_error() {
    let (tx, _rx) = mpsc::channel();
    assert!(
        IntModel { fail: true }
            .complete_stream(CompleteStreamInferenceModelRequest::new(
                "hi",
                ModelCompletionConfig::default(),
                tx,
            ))
            .is_err()
    );
}

#[test]
fn test_complete_stream_int_edge() {
    let (tx, rx) = mpsc::channel();
    drop(rx);
    let r = IntModel { fail: false }
        .complete_stream(CompleteStreamInferenceModelRequest::new(
            "",
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert_eq!(r.text(), "stream");
}

#[test]
fn test_complete_turn_stream_int_happy() {
    let (tx, rx) = mpsc::channel();
    let msgs = [("user", "hi")];
    let r = IntModel { fail: false }
        .complete_turn_stream(CompleteTurnStreamInferenceModelRequest::new(
            &msgs,
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert_eq!(r.text(), "turn");
    assert_eq!(rx.recv().unwrap(), 8);
}

#[test]
fn test_complete_turn_stream_int_error() {
    let (tx, _rx) = mpsc::channel();
    assert!(
        IntModel { fail: true }
            .complete_turn_stream(CompleteTurnStreamInferenceModelRequest::new(
                &[],
                ModelCompletionConfig::default(),
                tx,
            ))
            .is_err()
    );
}

#[test]
fn test_complete_turn_stream_int_edge() {
    let (tx, _rx) = mpsc::channel();
    let r = IntModel { fail: false }
        .complete_turn_stream(CompleteTurnStreamInferenceModelRequest::new(
            &[],
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert_eq!(r.text(), "turn");
}

#[test]
fn test_complete_turn_multimodal_stream_int_happy() {
    let (tx, rx) = mpsc::channel();
    let msgs = [("user", "hi")];
    let r = IntModel { fail: false }
        .complete_turn_multimodal_stream(CompleteTurnMultimodalStreamInferenceModelRequest::new(
            &msgs,
            &[],
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert_eq!(r.text(), "mm");
    assert_eq!(rx.recv().unwrap(), 9);
}

#[test]
fn test_complete_turn_multimodal_stream_int_error() {
    let (tx, _rx) = mpsc::channel();
    assert!(
        IntModel { fail: true }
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
fn test_complete_turn_multimodal_stream_int_edge() {
    let (tx, _rx) = mpsc::channel();
    let r = IntModel { fail: false }
        .complete_turn_multimodal_stream(CompleteTurnMultimodalStreamInferenceModelRequest::new(
            &[],
            &[],
            ModelCompletionConfig::default(),
            tx,
        ))
        .unwrap();
    assert_eq!(r.text(), "mm");
}
