use std::sync::{RwLock, mpsc};

use microinfer_serve_api::model::{
    CompleteInferenceModelRequest, CompleteStreamInferenceModelRequest,
    CompleteTurnStreamInferenceModelRequest, DecodeInferenceModelRequest,
    EmbedInferenceModelRequest, EncodeInferenceModelRequest, InferenceModel,
    ModelCompletionConfig, ModelError, PoolingMode,
};

/// Opaque session handle. Returned by `llminference_init`, consumed by the
/// other functions, freed by `llminference_destroy`.
pub struct LlmHandle {
    inner: RwLock<Option<Box<dyn InferenceModel>>>,
}

impl LlmHandle {
    /// Wrap a loaded model in a new session handle.
    pub fn new<M: InferenceModel + 'static>(model: M) -> Self {
        Self {
            inner: RwLock::new(Some(Box::new(model))),
        }
    }

    /// Run a non-streaming prompt completion.
    pub(crate) fn complete(&self, prompt: &str, config: ModelCompletionConfig) -> Result<String, ModelError> {
        let guard = self
            .inner
            .read()
            .map_err(|_| ModelError::Execution("handle lock poisoned".into()))?;
        let model = guard
            .as_ref()
            .ok_or_else(|| ModelError::Execution("handle destroyed".into()))?;
        model
            .complete(CompleteInferenceModelRequest::new(prompt, config))
            .map(|r| r.text().to_owned())
    }

    /// Run a streaming chat turn completion.
    pub(crate) fn complete_turn_stream(
        &self,
        messages: &[(&str, &str)],
        config: ModelCompletionConfig,
        tx: mpsc::Sender<u32>,
    ) -> Result<String, ModelError> {
        let guard = self
            .inner
            .read()
            .map_err(|_| ModelError::Execution("handle lock poisoned".into()))?;
        let model = guard
            .as_ref()
            .ok_or_else(|| ModelError::Execution("handle destroyed".into()))?;
        model
            .complete_turn_stream(CompleteTurnStreamInferenceModelRequest::new(
                messages, config, tx,
            ))
            .map(|r| r.text().to_owned())
    }

    /// Run a streaming prompt completion.
    pub(crate) fn complete_stream(
        &self,
        prompt: &str,
        config: ModelCompletionConfig,
        tx: mpsc::Sender<u32>,
    ) -> Result<String, ModelError> {
        let guard = self
            .inner
            .read()
            .map_err(|_| ModelError::Execution("handle lock poisoned".into()))?;
        let model = guard
            .as_ref()
            .ok_or_else(|| ModelError::Execution("handle destroyed".into()))?;
        model
            .complete_stream(CompleteStreamInferenceModelRequest::new(prompt, config, tx))
            .map(|r| r.text().to_owned())
    }

    /// Tokenize text into token IDs.
    pub(crate) fn encode(&self, text: &str) -> Result<Vec<u32>, ModelError> {
        let guard = self
            .inner
            .read()
            .map_err(|_| ModelError::Execution("handle lock poisoned".into()))?;
        let model = guard
            .as_ref()
            .ok_or_else(|| ModelError::Execution("handle destroyed".into()))?;
        model
            .encode(EncodeInferenceModelRequest::new(text))
            .map(|r| r.tokens().to_vec())
    }

    /// Detokenize token IDs into text.
    pub(crate) fn decode(&self, tokens: &[u32]) -> Result<String, ModelError> {
        let guard = self
            .inner
            .read()
            .map_err(|_| ModelError::Execution("handle lock poisoned".into()))?;
        let model = guard
            .as_ref()
            .ok_or_else(|| ModelError::Execution("handle destroyed".into()))?;
        model
            .decode(DecodeInferenceModelRequest::new(tokens))
            .map(|r| r.text().to_owned())
    }

    /// Compute an embedding vector for token IDs.
    pub(crate) fn embed(&self, token_ids: &[u32]) -> Result<Vec<f32>, ModelError> {
        let guard = self
            .inner
            .read()
            .map_err(|_| ModelError::Execution("handle lock poisoned".into()))?;
        let model = guard
            .as_ref()
            .ok_or_else(|| ModelError::Execution("handle destroyed".into()))?;
        model
            .embed(EmbedInferenceModelRequest::new(token_ids, PoolingMode::Mean))
            .map(|r| r.embedding().to_vec())
    }

    /// Drop the inner model (called by `FfiApi::destroy`).
    pub(crate) fn clear(&self) {
        if let Ok(mut guard) = self.inner.write() {
            guard.take();
        }
    }
}
