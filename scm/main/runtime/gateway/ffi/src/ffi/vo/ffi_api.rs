#![allow(clippy::missing_safety_doc)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Arc;

use llmodel_model_api::{
    LoadModelModelEngineRequest, ModelEngine, ModelEngineBuilder, ModelEngineSvc, ModelSource,
    OptProfile, RegisterWorkloadModelEngineRequest,
};
use llmodel_model_llmtensor_spi::SpiModelEngineSvc;
use llmodel_model_handler::ModelEngineHandler;
use llmtensor_quantization_api::{QuantKernelBuilder, QuantKernelSvc};
use llmtensor_quantization_math2lm_spi::SpiQuantKernelSvc;
use microinfer_generation_spi::SpiTextCompleter;
use microinfer_model_api::ModelCompletionConfig;
use microinfer_model_spi::SpiInferenceModel;
use microinfer_prefix_cache_spi::SpiPrefixCache;
use microinfer_runtime_spi::{LoadedConfig, ModelBackend, ModelSource as RuntimeModelSource};
use synchronous_workload_pattern::{WorkloadExecutorBuilder, WorkloadExecutorSvc};
use synchronous_workload_std::StdWorkloadExecutorSvc;

use super::{LlmError, LlmHandle, LlmTokenCallback};

/// C-ABI implementation backing `microinfer-runtime-ingress-gateway`.
pub struct FfiApi;

impl FfiApi {
    /// Load the model specified by `application.toml` and write an opaque handle to `*out_handle`.
    pub fn open(out_handle: *mut *mut LlmHandle) -> c_int {
        Self::wrap(|| {
            if out_handle.is_null() {
                return Err(LlmError::InvalidInput);
            }

            let loaded = LoadedConfig::load_config().map_err(|e| {
                tracing::error!(error = %e, "llminference_init: load_config failed");
                LlmError::LoadFailed
            })?;

            let profile = match loaded.app().runtime().opt_profile() {
                "optimized" | "aggressive" => OptProfile::Optimized,
                "baseline" => OptProfile::Baseline,
                other => {
                    tracing::error!(profile = %other, "llminference_init: unknown opt_profile");
                    return Err(LlmError::InvalidInput);
                }
            };

            let handle = match loaded.app().model().backend() {
                ModelBackend::NativeRust => {
                    let source = match loaded.app().model().source() {
                        RuntimeModelSource::Safetensors => {
                            let target = loaded
                                .app()
                                .model()
                                .path()
                                .or(loaded.app().model().id())
                                .ok_or(LlmError::LoadFailed)?;
                            ModelSource::Safetensors {
                                target: target.to_string(),
                                quantization_toml: loaded.merged_toml().to_string(),
                            }
                        }
                        RuntimeModelSource::Gguf => {
                            let path_str = loaded.app().model().path().ok_or(LlmError::LoadFailed)?;
                            ModelSource::Gguf {
                                path: PathBuf::from(path_str),
                            }
                        }
                    };
                    let exec = microinfer_runtime_spi::SpiWorkloadExecutor::from(Arc::new(
                        StdWorkloadExecutorSvc::builder(
                            StdWorkloadExecutorSvc::default(),
                            StdWorkloadExecutorSvc::default(),
                            StdWorkloadExecutorSvc::default(),
                            StdWorkloadExecutorSvc::default(),
                        )
                        .build(),
                    ));
                    let kernel = SpiQuantKernelSvc::builder(exec.clone()).build();
                    let engine = Arc::new(SpiModelEngineSvc::builder(kernel).build());
                    ModelEngineHandler::register_workload(
                        engine.as_ref(),
                        RegisterWorkloadModelEngineRequest::new(exec),
                    )
                    .map_err(|e| {
                        tracing::error!(error = %e, "llminference_init: register_workload failed");
                        LlmError::LoadFailed
                    })?;
                    let mmap_strategy = loaded.app().model().mmap_strategy();
                    let loaded_model = engine
                        .load_model(
                            LoadModelModelEngineRequest::new(source, profile)
                                .with_mmap_strategy(mmap_strategy),
                        )
                        .map_err(|e| {
                            tracing::error!(error = %e, "llminference_init: load_model failed");
                            LlmError::LoadFailed
                        })?;
                    let summary = loaded_model.summary();
                    let cache = SpiPrefixCache::from(1);
                    let completer = SpiTextCompleter::from((
                        Arc::clone(&engine),
                        summary.vocab_size(),
                        summary.max_seq_len(),
                        profile,
                        summary.eos_token_id(),
                        summary.bos_token_id(),
                        summary.chat_template().map(str::to_string),
                        Some(cache),
                    ));
                    let model = SpiInferenceModel::from((
                        engine,
                        summary.model_id().to_string(),
                        completer,
                    ));
                    Box::new(LlmHandle::new(model))
                }
                other => {
                    tracing::error!(backend = ?other, "llminference_init: backend not enabled");
                    return Err(LlmError::LoadFailed);
                }
            };
            unsafe {
                *out_handle = Box::into_raw(handle);
            }
            Ok(())
        })
    }

    /// Destroy a handle, dropping the inner model while keeping the outer pointer valid.
    pub fn destroy(handle: *mut LlmHandle) {
        if handle.is_null() {
            return;
        }
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let h = unsafe { &*handle };
            h.clear();
        }));
    }

    /// Run a single completion: prompt in, generated text out.
    pub fn complete(
        handle: *const LlmHandle,
        prompt: *const c_char,
        max_tokens: u32,
        temperature: f32,
        out_text: *mut *mut c_char,
    ) -> c_int {
        Self::wrap(|| {
            let h = unsafe { handle.as_ref() }.ok_or(LlmError::InvalidInput)?;
            let prompt_str = unsafe { Self::cstr_to_str(prompt)? };
            let max = if max_tokens == 0 { 256 } else { max_tokens as usize };
            if !temperature.is_finite() || temperature < 0.0 {
                return Err(LlmError::InvalidInput);
            }
            let config = ModelCompletionConfig::try_new(temperature, max, 40, 0.9, 1.0, None, None, false, false)
                .map_err(|_| LlmError::InvalidInput)?;
            let output = h.complete(prompt_str, config).map_err(|e| {
                tracing::error!(error = %e, "llminference_complete failed");
                LlmError::Runtime
            })?;
            let cs = CString::new(output).map_err(|_| LlmError::Internal)?;
            unsafe {
                *out_text = cs.into_raw();
            }
            Ok(())
        })
    }

    /// Run a single completion with the model's chat template applied.
    pub fn complete_chat(
        handle: *const LlmHandle,
        prompt: *const c_char,
        max_tokens: u32,
        temperature: f32,
        out_text: *mut *mut c_char,
    ) -> c_int {
        Self::wrap(|| {
            let h = unsafe { handle.as_ref() }.ok_or(LlmError::InvalidInput)?;
            let prompt_str = unsafe { Self::cstr_to_str(prompt)? };
            let max = if max_tokens == 0 { 256 } else { max_tokens as usize };
            if !temperature.is_finite() || temperature < 0.0 {
                return Err(LlmError::InvalidInput);
            }
            let config = ModelCompletionConfig::try_new(temperature, max, 40, 0.9, 1.0, None, None, false, false)
                .map_err(|_| LlmError::InvalidInput)?;
            let messages: [(&str, &str); 1] = [("user", prompt_str)];
            let (tx, _rx) = std::sync::mpsc::channel();
            let output = h
                .complete_turn_stream(&messages, config, tx)
                .map_err(|e| {
                    tracing::error!(error = %e, "llminference_complete_chat failed");
                    LlmError::Runtime
                })?;
            let cs = CString::new(output).map_err(|_| LlmError::Internal)?;
            unsafe {
                *out_text = cs.into_raw();
            }
            Ok(())
        })
    }

    /// Streaming completion: invokes `callback` for each generated token decoded from the stream.
    pub fn complete_stream(
        handle: *const LlmHandle,
        prompt: *const c_char,
        max_tokens: u32,
        temperature: f32,
        callback: LlmTokenCallback,
        user_data: *mut c_void,
    ) -> c_int {
        Self::wrap(|| {
            let h = unsafe { handle.as_ref() }.ok_or(LlmError::InvalidInput)?;
            let prompt_str = unsafe { Self::cstr_to_str(prompt)? };
            let max = if max_tokens == 0 { 256 } else { max_tokens as usize };
            if !temperature.is_finite() || temperature < 0.0 {
                return Err(LlmError::InvalidInput);
            }
            let config = ModelCompletionConfig::try_new(temperature, max, 40, 0.9, 1.0, None, None, false, false)
                .map_err(|_| LlmError::InvalidInput)?;
            let (tx, rx) = std::sync::mpsc::channel();
            let _ = h.complete_stream(prompt_str, config, tx).map_err(|e| {
                tracing::error!(error = %e, "llminference_complete_stream failed");
                LlmError::Runtime
            })?;
            while let Ok(token_id) = rx.try_recv() {
                let piece = match h.decode(&[token_id]) {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!(token_id, error = %e, "decode failed");
                        break;
                    }
                };
                let cstr = match CString::new(piece) {
                    Ok(c) => c,
                    Err(_) => break,
                };
                let keep_going = match catch_unwind(AssertUnwindSafe(|| callback(cstr.as_ptr(), user_data))) {
                    Ok(flag) => flag,
                    Err(_) => {
                        tracing::error!("llminference_complete_stream callback panicked");
                        false
                    }
                };
                if !keep_going {
                    break;
                }
            }
            Ok(())
        })
    }

    /// Compute a mean-pooled embedding for the given input text.
    pub fn embed(
        handle: *const LlmHandle,
        text: *const c_char,
        out_vec: *mut *mut f32,
        out_dim: *mut usize,
    ) -> c_int {
        Self::wrap(|| {
            let h = unsafe { handle.as_ref() }.ok_or(LlmError::InvalidInput)?;
            let text_str = unsafe { Self::cstr_to_str(text)? };
            let ids = h.encode(text_str).map_err(|e| {
                tracing::error!(error = %e, "llminference_embed tokenize failed");
                LlmError::Runtime
            })?;
            let vec = h.embed(&ids).map_err(|e| {
                tracing::error!(error = %e, "llminference_embed failed");
                LlmError::Runtime
            })?;
            let dim = vec.len();
            let mut boxed = vec.into_boxed_slice();
            let p = boxed.as_mut_ptr();
            std::mem::forget(boxed);
            unsafe {
                *out_vec = p;
                *out_dim = dim;
            }
            Ok(())
        })
    }

    /// Tokenize `text` and write the token ids to `*out_ids`, length in `*out_len`.
    pub fn tokenize(
        handle: *const LlmHandle,
        text: *const c_char,
        out_ids: *mut *mut u32,
        out_len: *mut usize,
    ) -> c_int {
        Self::wrap(|| {
            let h = unsafe { handle.as_ref() }.ok_or(LlmError::InvalidInput)?;
            let text_str = unsafe { Self::cstr_to_str(text)? };
            let ids = h.encode(text_str).map_err(|e| {
                tracing::error!(error = %e, "llminference_tokenize failed");
                LlmError::Runtime
            })?;
            let len = ids.len();
            let mut boxed = ids.into_boxed_slice();
            let p = boxed.as_mut_ptr();
            std::mem::forget(boxed);
            unsafe {
                *out_ids = p;
                *out_len = len;
            }
            Ok(())
        })
    }

    /// Return the token count for `text`.
    pub fn token_count(
        handle: *const LlmHandle,
        text: *const c_char,
        out_count: *mut usize,
    ) -> c_int {
        Self::wrap(|| {
            let h = unsafe { handle.as_ref() }.ok_or(LlmError::InvalidInput)?;
            let text_str = unsafe { Self::cstr_to_str(text)? };
            let ids = h.encode(text_str).map_err(|e| {
                tracing::error!(error = %e, "llminference_token_count failed");
                LlmError::Runtime
            })?;
            unsafe {
                *out_count = ids.len();
            }
            Ok(())
        })
    }

    /// Free a string returned by `complete` or `complete_chat`.
    pub fn free_string(s: *mut c_char) {
        if s.is_null() {
            return;
        }
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _ = unsafe { CString::from_raw(s) };
        }));
    }

    /// Free an f32 array returned by `embed`.
    pub fn free_floats(p: *mut f32, len: usize) {
        if p.is_null() || len == 0 {
            return;
        }
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            let _ = Box::from_raw(std::slice::from_raw_parts_mut(p, len));
        }));
    }

    /// Free a u32 array returned by `tokenize`.
    pub fn free_u32s(p: *mut u32, len: usize) {
        if p.is_null() || len == 0 {
            return;
        }
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            let _ = Box::from_raw(std::slice::from_raw_parts_mut(p, len));
        }));
    }

    fn wrap<F: FnOnce() -> Result<(), LlmError>>(f: F) -> c_int {
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(())) => LlmError::Ok as c_int,
            Ok(Err(e)) => e as c_int,
            Err(_) => LlmError::Panic as c_int,
        }
    }

    unsafe fn cstr_to_str<'a>(p: *const c_char) -> Result<&'a str, LlmError> {
        if p.is_null() {
            return Err(LlmError::InvalidInput);
        }
        unsafe { CStr::from_ptr(p) }
            .to_str()
            .map_err(|_| LlmError::InvalidInput)
    }
}
