use std::os::raw::{c_char, c_int, c_void};

use infer_hardware_api::{Hardware, HardwareBuilder, HardwareSvc};
use infer_hardware_spi::SpiHardwareSvc;
use infer_workload_engine_api::{WorkloadEngineBuilder, WorkloadEngineSvc};
use infer_workload_engine_std::StdWorkloadEngineSvc;
use microinfer_runtime_spi::{FfiApi, InferCli, LlmHandle, LlmTokenCallback};

/// Handler facade delegating C-ABI calls from `microinfer-ffi` to [`FfiApi`].
pub struct FfiHandler;

impl FfiHandler {
    /// Probe host hardware, register the workload engine, and load the model specified by `application.toml`.
    pub fn open(out_handle: *mut *mut LlmHandle) -> c_int {
        if let Ok(profile) = SpiHardwareSvc::builder(SpiHardwareSvc).build().probe_profile() {
            llmmodel_kernel::register_hardware_profile(profile.clone());
            swe_ml_tensor::register_hardware_profile(profile);
            let engine = StdWorkloadEngineSvc::builder(llmmodel_kernel::LlmodelWorkloadClassifier).build();
            InferCli::register_workload_engine(engine);
        }
        FfiApi::open(
            out_handle,
            |source, id, path, profile, merged_toml| {
                let kind = match source {
                    microinfer_runtime_spi::ModelSource::Safetensors => {
                        microinfer_model_handler::ModelSourceKind::Safetensors
                    }
                    microinfer_runtime_spi::ModelSource::Gguf => {
                        microinfer_model_handler::ModelSourceKind::Gguf
                    }
                };
                microinfer_model_handler::ModelHandler::load_native_with_cache(
                    kind,
                    id,
                    path,
                    profile,
                    merged_toml,
                    1,
                )
                .map_err(|e| {
                    eprintln!("llminference_init: model load failed: {}", e);
                    microinfer_runtime_spi::LlmError::LoadFailed
                })
            },
        )
    }

    /// Destroy a handle, releasing the inner model.
    pub fn destroy(handle: *mut LlmHandle) {
        FfiApi::destroy(handle)
    }

    /// Run a single completion: prompt in, generated text out.
    pub fn complete(
        handle: *const LlmHandle,
        prompt: *const c_char,
        max_tokens: u32,
        temperature: f32,
        out_text: *mut *mut c_char,
    ) -> c_int {
        FfiApi::complete(handle, prompt, max_tokens, temperature, out_text)
    }

    /// Run a single completion with the model's chat template applied.
    pub fn complete_chat(
        handle: *const LlmHandle,
        prompt: *const c_char,
        max_tokens: u32,
        temperature: f32,
        out_text: *mut *mut c_char,
    ) -> c_int {
        FfiApi::complete_chat(handle, prompt, max_tokens, temperature, out_text)
    }

    /// Streaming completion: calls `callback` for each generated token.
    pub fn complete_stream(
        handle: *const LlmHandle,
        prompt: *const c_char,
        max_tokens: u32,
        temperature: f32,
        callback: LlmTokenCallback,
        user_data: *mut c_void,
    ) -> c_int {
        FfiApi::complete_stream(handle, prompt, max_tokens, temperature, callback, user_data)
    }

    /// Compute a mean-pooled embedding for the given input text.
    pub fn embed(
        handle: *const LlmHandle,
        text: *const c_char,
        out_vec: *mut *mut f32,
        out_dim: *mut usize,
    ) -> c_int {
        FfiApi::embed(handle, text, out_vec, out_dim)
    }

    /// Tokenize `text` and write the token ids to `*out_ids`.
    pub fn tokenize(
        handle: *const LlmHandle,
        text: *const c_char,
        out_ids: *mut *mut u32,
        out_len: *mut usize,
    ) -> c_int {
        FfiApi::tokenize(handle, text, out_ids, out_len)
    }

    /// Return just the token count for `text`.
    pub fn token_count(
        handle: *const LlmHandle,
        text: *const c_char,
        out_count: *mut usize,
    ) -> c_int {
        FfiApi::token_count(handle, text, out_count)
    }

    /// Free a string returned by `complete` or `complete_chat`.
    pub fn free_string(s: *mut c_char) {
        FfiApi::free_string(s)
    }

    /// Free an f32 array returned by `embed`.
    pub fn free_floats(p: *mut f32, len: usize) {
        FfiApi::free_floats(p, len)
    }

    /// Free a u32 array returned by `tokenize`.
    pub fn free_u32s(p: *mut u32, len: usize) {
        FfiApi::free_u32s(p, len)
    }
}


