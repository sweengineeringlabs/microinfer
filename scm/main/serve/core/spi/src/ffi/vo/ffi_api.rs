#![allow(clippy::missing_safety_doc)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

use llmmodel_layers::PoolingStrategy;
use llmmodel_loader::{DefaultLoader, LoadModel};
use llmmodel_model::OptProfile;

use super::{LlmError, LlmHandle, LlmTokenCallback};
use crate::{CompletionParams, DefaultModel, Model, ModelSource};

/// C-ABI implementation backing `microinfer-ffi`.
pub struct FfiApi;

impl FfiApi {
    /// Load the model specified by `application.toml` and write an opaque handle to `*out_handle`.
    ///
    /// # Safety
    /// `out_handle` must point to writable memory holding a pointer.
    pub fn init(out_handle: *mut *mut LlmHandle) -> c_int {
        Self::wrap(|| {
            if out_handle.is_null() {
                return Err(LlmError::InvalidInput);
            }

            let loaded = crate::LoadedConfig::load_config().map_err(|e| {
                log::error!("llminference_init: load_config failed: {}", e);
                LlmError::LoadFailed
            })?;

            let profile = match loaded.app().runtime().opt_profile() {
                "optimized" => OptProfile::Optimized,
                "baseline" => OptProfile::Baseline,
                "aggressive" => OptProfile::Aggressive,
                other => {
                    log::error!("llminference_init: unknown [runtime].opt_profile '{}'", other);
                    return Err(LlmError::InvalidInput);
                }
            };
            profile.apply().map_err(|e| {
                log::error!("llminference_init: profile.apply failed: {}", e);
                LlmError::LoadFailed
            })?;

            let loader = DefaultLoader::new();
            let model: Box<dyn Model> = match loaded.app().model().source() {
                ModelSource::Safetensors => {
                    let id = loaded.app().model().id().ok_or_else(|| {
                        log::error!(
                            "llminference_init: [model].source=safetensors requires [model].id"
                        );
                        LlmError::InvalidInput
                    })?;
                    let m = loader
                        .load_safetensors(id, profile, loaded.merged_toml())
                        .map_err(|e| {
                            log::error!("llminference_init: load_safetensors failed: {}", e);
                            LlmError::LoadFailed
                        })?;
                    Box::new(DefaultModel::from(m))
                }
                ModelSource::Gguf => {
                    let path = loaded.app().model().path().ok_or_else(|| {
                        log::error!("llminference_init: [model].source=gguf requires [model].path");
                        LlmError::InvalidInput
                    })?;
                    let m = loader
                        .load_gguf(std::path::Path::new(path), profile)
                        .map_err(|e| {
                            log::error!("llminference_init: load_gguf failed: {}", e);
                            LlmError::LoadFailed
                        })?;
                    Box::new(DefaultModel::from(m))
                }
            };

            let handle = Box::new(LlmHandle::new(model));
            unsafe {
                *out_handle = Box::into_raw(handle);
            }
            Ok(())
        })
    }

    /// Destroy a handle, dropping the inner model while keeping the outer pointer valid.
    ///
    /// # Safety
    /// `handle` must be null or a pointer returned by `init`.
    pub fn destroy(handle: *mut LlmHandle) {
        if handle.is_null() {
            return;
        }
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let h = unsafe { &*handle };
            if let Ok(mut guard) = h.inner().write() {
                let _ = guard.take();
            }
        }));
    }

    /// Run a single completion: prompt in, generated text out.
    ///
    /// # Safety
    /// `handle` is valid, `prompt` is a NUL-terminated UTF-8 string, `out_text` is writable.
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

            let guard = h.inner().read().map_err(|_| LlmError::Internal)?;
            let model = guard.as_ref().ok_or(LlmError::Destroyed)?;

            let mut completer = model.open_text_completer();
            let max = if max_tokens == 0 { 256 } else { max_tokens as usize };
            let params = CompletionParams::new(temperature, max);
            let output = completer.complete(prompt_str, &params).map_err(|e| {
                log::error!("llminference_complete: generate failed: {}", e);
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
    ///
    /// # Safety
    /// Same as `complete`.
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

            let guard = h.inner().read().map_err(|_| LlmError::Internal)?;
            let model = guard.as_ref().ok_or(LlmError::Destroyed)?;

            let mut completer = model.open_text_completer();
            let max = if max_tokens == 0 { 256 } else { max_tokens as usize };
            let params = CompletionParams::new(temperature, max);

            let messages: [(&str, &str); 1] = [("user", prompt_str)];
            let output = completer
                .complete_turn_stream(&messages, &params, &mut |_| true)
                .map_err(|e| {
                    log::error!("llminference_complete_chat: generate_turn_stream failed: {}", e);
                    LlmError::Runtime
                })?;

            let cs = CString::new(output).map_err(|_| LlmError::Internal)?;
            unsafe {
                *out_text = cs.into_raw();
            }
            Ok(())
        })
    }

    /// Streaming completion: calls `callback` for each generated token as it's decoded.
    ///
    /// # Safety
    /// `handle` is valid, `prompt` is UTF-8, `callback` and `user_data` remain valid for the call.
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
            let cb = callback;

            let guard = h.inner().read().map_err(|_| LlmError::Internal)?;
            let model = guard.as_ref().ok_or(LlmError::Destroyed)?;

            struct Ctx(*mut c_void);
            unsafe impl Send for Ctx {}
            let ctx = Ctx(user_data);

            let tokenizer = model.tokenizer();
            let mut completer = model.open_text_completer();
            let max = if max_tokens == 0 { 256 } else { max_tokens as usize };
            let params = CompletionParams::new(temperature, max);

            let _ = completer
                .complete_stream(prompt_str, &params, &mut |token_id| {
                    let piece = match tokenizer.decode(&[token_id]) {
                        Ok(s) => s,
                        Err(e) => {
                            log::warn!(
                                "llminference_complete_stream: decode failed for token {}: {}",
                                token_id,
                                e
                            );
                            return false;
                        }
                    };
                    let cstr = match CString::new(piece) {
                        Ok(c) => c,
                        Err(_) => return false,
                    };
                    match catch_unwind(AssertUnwindSafe(|| cb(cstr.as_ptr(), ctx.0))) {
                        Ok(continue_flag) => continue_flag,
                        Err(_) => {
                            log::error!("llminference_complete_stream: user callback panicked");
                            false
                        }
                    }
                })
                .map_err(|e| {
                    log::error!("llminference_complete_stream: generate_stream failed: {}", e);
                    LlmError::Runtime
                })?;

            Ok(())
        })
    }

    /// Compute a mean-pooled embedding for the given input text.
    ///
    /// # Safety
    /// See `complete`.
    pub fn embed(
        handle: *const LlmHandle,
        text: *const c_char,
        out_vec: *mut *mut f32,
        out_dim: *mut usize,
    ) -> c_int {
        Self::wrap(|| {
            let h = unsafe { handle.as_ref() }.ok_or(LlmError::InvalidInput)?;
            let text_str = unsafe { Self::cstr_to_str(text)? };

            let guard = h.inner().read().map_err(|_| LlmError::Internal)?;
            let model = guard.as_ref().ok_or(LlmError::Destroyed)?;

            let ids = model.tokenizer().encode(text_str).map_err(|e| {
                log::error!("llminference_embed: tokenize failed: {}", e);
                LlmError::Runtime
            })?;

            let vec = model
                .embed(&ids, PoolingStrategy::Mean)
                .map_err(|e| {
                    log::error!("llminference_embed: embed failed: {}", e);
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
    ///
    /// # Safety
    /// See `complete`.
    pub fn tokenize(
        handle: *const LlmHandle,
        text: *const c_char,
        out_ids: *mut *mut u32,
        out_len: *mut usize,
    ) -> c_int {
        Self::wrap(|| {
            let h = unsafe { handle.as_ref() }.ok_or(LlmError::InvalidInput)?;
            let text_str = unsafe { Self::cstr_to_str(text)? };

            let guard = h.inner().read().map_err(|_| LlmError::Internal)?;
            let model = guard.as_ref().ok_or(LlmError::Destroyed)?;

            let ids = model.tokenizer().encode(text_str).map_err(|e| {
                log::error!("llminference_tokenize: tokenize failed: {}", e);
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
    ///
    /// # Safety
    /// See `complete`.
    pub fn token_count(
        handle: *const LlmHandle,
        text: *const c_char,
        out_count: *mut usize,
    ) -> c_int {
        Self::wrap(|| {
            let h = unsafe { handle.as_ref() }.ok_or(LlmError::InvalidInput)?;
            let text_str = unsafe { Self::cstr_to_str(text)? };
            let guard = h.inner().read().map_err(|_| LlmError::Internal)?;
            let model = guard.as_ref().ok_or(LlmError::Destroyed)?;
            let ids = model.tokenizer().encode(text_str).map_err(|e| {
                log::error!("llminference_token_count: tokenize failed: {}", e);
                LlmError::Runtime
            })?;
            unsafe {
                *out_count = ids.len();
            }
            Ok(())
        })
    }

    /// Free a string returned by `complete` or `complete_chat`.
    ///
    /// # Safety
    /// `s` must be null or a pointer previously returned by `complete` / `complete_chat`.
    pub fn free_string(s: *mut c_char) {
        if s.is_null() {
            return;
        }
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _ = unsafe { CString::from_raw(s) };
        }));
    }

    /// Free an f32 array returned by `embed`.
    ///
    /// # Safety
    /// `p` must be null or a pointer returned by `embed` with matching `len`.
    pub fn free_floats(p: *mut f32, len: usize) {
        if p.is_null() || len == 0 {
            return;
        }
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            let _ = Box::from_raw(std::slice::from_raw_parts_mut(p, len));
        }));
    }

    /// Free a u32 array returned by `tokenize`.
    ///
    /// # Safety
    /// `p` must be null or a pointer returned by `tokenize` with matching `len`.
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
