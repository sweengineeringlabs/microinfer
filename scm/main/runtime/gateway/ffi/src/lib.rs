//! C-ABI bindings for llminference — `libllminference.{so,dll,dylib}`.

mod ffi;

use std::os::raw::{c_char, c_int, c_void};

pub use ffi::{LlmError, LlmHandle, LlmTokenCallback};

/// Load the model specified by `application.toml`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn llminference_init(out_handle: *mut *mut LlmHandle) -> c_int {
    ffi::FfiApi::open(out_handle)
}

/// Destroy a handle, releasing the inner model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn llminference_destroy(handle: *mut LlmHandle) {
    ffi::FfiApi::destroy(handle)
}

/// Run a single completion: prompt in, generated text out.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn llminference_complete(
    handle: *const LlmHandle,
    prompt: *const c_char,
    max_tokens: u32,
    temperature: f32,
    out_text: *mut *mut c_char,
) -> c_int {
    ffi::FfiApi::complete(handle, prompt, max_tokens, temperature, out_text)
}

/// Run a single completion with the model's chat template applied.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn llminference_complete_chat(
    handle: *const LlmHandle,
    prompt: *const c_char,
    max_tokens: u32,
    temperature: f32,
    out_text: *mut *mut c_char,
) -> c_int {
    ffi::FfiApi::complete_chat(handle, prompt, max_tokens, temperature, out_text)
}

/// Streaming completion: calls `callback` for each generated token.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn llminference_complete_stream(
    handle: *const LlmHandle,
    prompt: *const c_char,
    max_tokens: u32,
    temperature: f32,
    callback: LlmTokenCallback,
    user_data: *mut c_void,
) -> c_int {
    ffi::FfiApi::complete_stream(handle, prompt, max_tokens, temperature, callback, user_data)
}

/// Compute a mean-pooled embedding for the given input text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn llminference_embed(
    handle: *const LlmHandle,
    text: *const c_char,
    out_vec: *mut *mut f32,
    out_dim: *mut usize,
) -> c_int {
    ffi::FfiApi::embed(handle, text, out_vec, out_dim)
}

/// Tokenize `text` and write the token ids to `*out_ids`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn llminference_tokenize(
    handle: *const LlmHandle,
    text: *const c_char,
    out_ids: *mut *mut u32,
    out_len: *mut usize,
) -> c_int {
    ffi::FfiApi::tokenize(handle, text, out_ids, out_len)
}

/// Return just the token count for `text`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn llminference_token_count(
    handle: *const LlmHandle,
    text: *const c_char,
    out_count: *mut usize,
) -> c_int {
    ffi::FfiApi::token_count(handle, text, out_count)
}

/// Free a string returned by `llminference_complete` or `llminference_complete_chat`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn llminference_free_string(s: *mut c_char) {
    ffi::FfiApi::free_string(s)
}

/// Free an f32 array returned by `llminference_embed`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn llminference_free_floats(p: *mut f32, len: usize) {
    ffi::FfiApi::free_floats(p, len)
}

/// Free a u32 array returned by `llminference_tokenize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn llminference_free_u32s(p: *mut u32, len: usize) {
    ffi::FfiApi::free_u32s(p, len)
}
