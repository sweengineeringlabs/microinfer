#![allow(clippy::missing_safety_doc)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

use llmmodel_model::OptProfile;

use super::{LlmError, LlmTokenCallback};
use crate::backend::{ModelBackend, NativeRustBackendLoader};
use crate::ffi::LlmHandle;
use crate::spi::SpiInferenceModel;
use microinfer_serve_api::model::ModelCompletionConfig;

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

            let handle = match loaded.app().model().backend() {
                ModelBackend::NativeRust => {
                    let model = SpiInferenceModel::from(
                        NativeRustBackendLoader::load(
                            loaded.app().model(),
                            profile,
                            loaded.merged_toml(),
                        )
                        .map_err(|e| {
                            log::error!("llminference_init: model load failed: {}", e);
                            LlmError::LoadFailed
                        })?,
                    );
                    Box::new(LlmHandle::new(model))
                }
                #[cfg(feature = "backend-llama-cpp")]
                ModelBackend::LlamaCpp => {
                    let model = crate::llamacpp::LlamaCppBackendLoader::default()
                        .load_model(loaded.app().model(), profile, loaded.merged_toml())
                        .map_err(|e| {
                            log::error!("llminference_init: model load failed: {}", e);
                            LlmError::LoadFailed
                        })?;
                    Box::new(LlmHandle::new(model))
                }
                #[cfg(not(feature = "backend-llama-cpp"))]
                other => {
                    log::error!(
                        "llminference_init: [model].backend = {:?} is not enabled",
                        other
                    );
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
    ///
    /// # Safety
    /// `handle` must be null or a pointer returned by `init`.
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

            let max = if max_tokens == 0 { 256 } else { max_tokens as usize };
            if !temperature.is_finite() || temperature < 0.0 {
                return Err(LlmError::InvalidInput);
            }
            let config = ModelCompletionConfig::try_new(temperature, max, 40, 0.9, 1.0, None, None, false, false)
                .map_err(|_| LlmError::InvalidInput)?;
            let output = h.complete(prompt_str, config).map_err(|e| {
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

            struct Ctx(*mut c_void);
            unsafe impl Send for Ctx {}
            let ctx = Ctx(user_data);

            let max = if max_tokens == 0 { 256 } else { max_tokens as usize };
            if !temperature.is_finite() || temperature < 0.0 {
                return Err(LlmError::InvalidInput);
            }
            let config = ModelCompletionConfig::try_new(temperature, max, 40, 0.9, 1.0, None, None, false, false)
                .map_err(|_| LlmError::InvalidInput)?;

            let (tx, rx) = std::sync::mpsc::channel();
            let res = std::thread::scope(|s| {
                let handle = s.spawn(move || h.complete_stream(prompt_str, config, tx));
                while let Ok(token_id) = rx.recv() {
                    let piece = match h.decode(&[token_id]) {
                        Ok(s) => s,
                        Err(e) => {
                            log::warn!(
                                "llminference_complete_stream: decode failed for token {}: {}",
                                token_id,
                                e
                            );
                            break;
                        }
                    };
                    let cstr = match CString::new(piece) {
                        Ok(c) => c,
                        Err(_) => break,
                    };
                    let continue_flag =
                        match catch_unwind(AssertUnwindSafe(|| cb(cstr.as_ptr(), ctx.0))) {
                            Ok(flag) => flag,
                            Err(_) => {
                                log::error!("llminference_complete_stream: user callback panicked");
                                false
                            }
                        };
                    if !continue_flag {
                        break;
                    }
                }
                drop(rx);
                handle.join().unwrap_or_else(|_| {
                    Err(microinfer_serve_api::model::ModelError::Execution(
                        "complete_stream worker panicked".into(),
                    ))
                })
            });
            let _ = res.map_err(|e| {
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

            let ids = h.encode(text_str).map_err(|e| {
                log::error!("llminference_embed: tokenize failed: {}", e);
                LlmError::Runtime
            })?;

            let vec = h.embed(&ids).map_err(|e| {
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

            let ids = h.encode(text_str).map_err(|e| {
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
            let ids = h.encode(text_str).map_err(|e| {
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
