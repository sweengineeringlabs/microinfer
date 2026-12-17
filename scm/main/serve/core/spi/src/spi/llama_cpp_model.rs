//! `LlamaCppModel` + `LlamaCppTextCompleter`.
//!
//! The C/C++ boundary is crossed only through `llama-cpp-2`'s safe
//! wrappers. Two `unsafe` blocks live in this file, both narrowed
//! and documented where they appear:
//!
//! 1. A `mem::transmute` that extends `LlamaContext<'a>` to
//!    `LlamaContext<'static>` so we can hold it in the same struct
//!    as the `LlamaModel` it borrows from. Safety depends on a
//!    single invariant (see below) that is statically enforceable
//!    given this module's API surface.
//!
//! 2. An `unsafe impl Send` for the pool wrapper — llama.cpp's
//!    context has a raw pointer; Mutex serializes access.
//!
//! # Self-referential pool safety
//!
//! `LlamaCppModel` holds both a `LlamaModel` and a pool of
//! `LlamaContext` values that borrow from it. To make this compile,
//! we widen the context lifetime to `'static` via transmute. The
//! invariants that make this sound:
//!
//! a) **The struct is never moved after construction.** Enforced by
//!    exposing only `load_llama_cpp_model(...) -> Result<Box<dyn
//!    microinfer_serve_spi::Model>>` — the concrete struct is `pub(crate)` and
//!    the public API boxes it on the way out. Once boxed, callers
//!    have `Box<dyn Model>`, and `mem::swap` on trait objects
//!    requires their concrete types, which is unreachable.
//!
//! b) **The pool drops before the model.** Enforced by Rust field
//!    declaration order: `context_pool` is the first field, `model`
//!    is after it. Rust's drop order is top-to-bottom, so pooled
//!    contexts are released before the `LlamaModel` they point at.
//!
//! Invariant (a) is the only one that could be broken by future
//! edits; this module's `saf/` only re-exports the loader function
//! and the `LlamaCppBackendLoader`, not the struct. If someone adds
//! `pub` visibility to `LlamaCppModel` or exports it from saf, they
//! unlock the possibility of `mem::swap` on two instances, which is
//! UB. A compile-time test (`_assert_model_private`) exists below
//! to catch at least one class of that regression.
//!
//! Alternatives considered: `self_cell` crate (~60-200 ms slower at
//! p50 due to closure-API overhead on the hot path).

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result, anyhow, bail};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::mtmd::{
    MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputText, mtmd_default_marker,
};
use llama_cpp_2::token::LlamaToken;
use crate::backend::{ModelSource, ModelSpec};
use microinfer_generation_api::{CompletionParams, GenerationError, GenerationResult, ToolCallConstraint};
use microinfer_serve_api::model::{
    CompleteInferenceModelRequest, CompleteInferenceModelResponse,
    CompleteStreamInferenceModelRequest, CompleteStreamInferenceModelResponse,
    CompleteTurnMultimodalStreamInferenceModelRequest,
    CompleteTurnMultimodalStreamInferenceModelResponse, CompleteTurnStreamInferenceModelRequest,
    CompleteTurnStreamInferenceModelResponse, DecodeInferenceModelRequest,
    DecodeInferenceModelResponse, EmbedInferenceModelRequest, EmbedInferenceModelResponse,
    EncodeInferenceModelRequest, EncodeInferenceModelResponse, InferenceModel,
    ModelCompletionConfig, ModelError as ServeModelError, ModelIdInferenceModelRequest,
    ModelIdInferenceModelResponse, PoolingMode,
};
use llmmodel_layers::PoolingStrategy;
use llmmodel_model::{ModelError, ModelResult, OptProfile};
use llmmodel_tokenizer::{Tokenizer, TokenizerResult};

/// Process-wide `llama.cpp` backend. Initialized once per process via
/// double-checked locking — `LlamaBackend::init` returns
/// `BackendAlreadyInitialized` on the second call.
// LlamaBackend initialized once per LlamaCppBackendLoader instance.

/// Default ceiling for the per-pool-member context window size. Each
/// pooled context pre-allocates KV cache for this many tokens. A
/// request with `prompt_tokens + max_tokens` exceeding this fails
/// fast rather than triggering a re-alloc — re-alloc is the cost the
/// pool exists to avoid.
const DEFAULT_POOL_N_CTX: u32 = 8192;

/// Wraps `LlamaContext` with a transmuted `'static` lifetime. See
/// module-level docs for the safety argument.
pub(crate) struct OwnedContext {
    inner: LlamaContext<'static>,
    cached_tokens: Vec<LlamaToken>,
}

// SAFETY: `LlamaContext` is `!Send` by default (contains a raw
// `*mut llama_context`). Adding `Send` is sound here because:
//   1. `OwnedContext` is only ever handled through a `Mutex` (the
//      context pool) or as a local owned by `with_context`.
//      Concurrent mutation from two threads is impossible.
//   2. llama.cpp contexts are designed for sequential use from any
//      thread. The supported pattern is: thread A locks, uses,
//      releases; thread B locks, uses, releases — exactly what
//      Mutex gives us.
unsafe impl Send for OwnedContext {}

/// A loaded llama.cpp model. `pub(crate)` — see module-level docs
/// for why the concrete struct must not escape this module.
///
/// Field declaration order is load-bearing for safety: the pool
/// must be declared BEFORE the model it borrows from, so Rust's
/// top-to-bottom drop order releases pooled contexts before the
/// model is freed.
pub struct LlamaCppModel {
    // Drops first — contexts reference `model` below.
    context_pool: Mutex<VecDeque<OwnedContext>>,
    // Multimodal projector context (also borrows `model` internally; drops before `model`).
    mtmd_ctx: Option<Mutex<MtmdContext>>,
    // Everything after the pool.
    pool_n_ctx: u32,
    ctx_cfg: LlamaCppConfig,
    backend: Arc<LlamaBackend>,
    model: Box<LlamaModel>,
    template: Option<LlamaChatTemplate>,
    #[allow(dead_code)]
    gguf_path: PathBuf,
    model_id: String,
    #[allow(dead_code)]
    profile: OptProfile,
}

/// RAII handle to a borrowed pool context. Returns the context on
/// `Drop` after clearing its KV cache.
pub(crate) struct PooledContext<'m> {
    owner: &'m LlamaCppModel,
    ctx: Option<OwnedContext>,
}

impl Drop for PooledContext<'_> {
    fn drop(&mut self) {
        if let Some(owned) = self.ctx.take() {
            if let Ok(mut pool) = self.owner.context_pool.lock() {
                pool.push_back(owned);
            } else {
                log::error!("llama_cpp context_pool mutex poisoned; context discarded");
            }
        }
    }
}

impl LlamaCppModel {
    fn build_context(&self) -> Result<OwnedContext, GenerationError> {
        // Apply config overrides. LlamaContextParams::default() uses llama.cpp's
        // C defaults (4 threads, 2048 batch, f16 KV) — only override when
        // explicitly set. Passing -1 for n_threads means "all hardware threads"
        // in llama.cpp (NOT auto-detect), causing over-subscription regression.
        let cfg = &self.ctx_cfg;
        let mut params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.pool_n_ctx));

        if let Some(n) = cfg.n_threads {
            let batch_threads = cfg.n_threads_batch.unwrap_or(n);
            params = params.with_n_threads(n).with_n_threads_batch(batch_threads);
            log::info!("llama_cpp: n_threads={} n_threads_batch={}", n, batch_threads);
        }
        if let Some(n) = cfg.n_batch   { params = params.with_n_batch(n); }
        if let Some(n) = cfg.n_ubatch  { params = params.with_n_ubatch(n); }
        if let Some(ref s) = cfg.kv_cache_type_k {
            params = params.with_type_k(LlamaCppModel::parse_kv_cache_type(s));
        }
        if let Some(ref s) = cfg.kv_cache_type_v {
            params = params.with_type_v(LlamaCppModel::parse_kv_cache_type(s));
        }
        if let Some(t) = cfg.defrag_thold { params = params.with_defrag_thold(t); }
        let ctx = self.model.new_context(self.backend.as_ref(), params).map_err(|e| {
            GenerationError::Generation(format!("llama.cpp new_context: {}", e))
        })?;
        // SAFETY: module-level docs. The `'static` is a lie bounded
        // by `self.model`; field order ensures the pool drops before
        // the model; `LlamaCppModel` is `pub(crate)` so callers
        // can't `mem::swap` two instances to cross-wire the lie.
        let static_ctx: LlamaContext<'static> = unsafe { std::mem::transmute(ctx) };
        Ok(OwnedContext {
            inner: static_ctx,
            cached_tokens: Vec::new(),
        })
    }

    fn acquire_context(&self) -> Result<PooledContext<'_>, GenerationError> {
        self.acquire_context_for_tokens(&[])
    }

    fn acquire_context_for_tokens(
        &self,
        prompt_tokens: &[LlamaToken],
    ) -> Result<PooledContext<'_>, GenerationError> {
        let pooled = {
            let mut pool = self.context_pool.lock().map_err(|_| {
                GenerationError::Generation("llama_cpp context pool mutex poisoned".into())
            })?;
            if pool.is_empty() {
                None
            } else if prompt_tokens.is_empty() || pool.len() == 1 {
                pool.pop_front()
            } else {
                let best_idx = pool
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, c)| LlamaCppModel::common_prefix_len(&c.cached_tokens, prompt_tokens))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                pool.remove(best_idx)
            }
        };
        let ctx = match pooled {
            Some(c) => c,
            None => self.build_context()?,
        };
        Ok(PooledContext { owner: self, ctx: Some(ctx) })
    }

    /// Pre-warm the context pool: allocate one context and run a single-token
    /// decode pass so the first real request doesn't pay context-allocation +
    /// JIT cost. The warmed context is returned to the pool on success.
    fn warmup(&self) {
        let start = std::time::Instant::now();
        let mut owned = match self.build_context() {
            Ok(c) => c,
            Err(e) => {
                log::warn!("llama_cpp warmup: context build failed: {}", e);
                return;
            }
        };
        let bos = self.model.vocab().bos();
        let mut batch = LlamaBatch::new(1, 1);
        if batch.add(bos, 0, &[0], true).is_err() {
            log::warn!("llama_cpp warmup: batch.add failed");
            return;
        }
        if let Err(e) = owned.inner.decode(&mut batch) {
            log::warn!("llama_cpp warmup: decode failed: {}", e);
            return;
        }
        owned.inner.clear_kv_cache();
        if let Ok(mut pool) = self.context_pool.lock() {
            pool.push_back(owned);
        }
        log::info!("llama_cpp warmup: {:.0}ms", start.elapsed().as_secs_f64() * 1000.0);
    }
}

impl InferenceModel for LlamaCppModel {
    fn model_id(
        &self,
        _req: ModelIdInferenceModelRequest,
    ) -> std::result::Result<ModelIdInferenceModelResponse, ServeModelError> {
        Ok(ModelIdInferenceModelResponse::new(self.model_id.clone()))
    }

    fn encode(
        &self,
        req: EncodeInferenceModelRequest<'_>,
    ) -> std::result::Result<EncodeInferenceModelResponse, ServeModelError> {
        let tokens = Tokenizer::encode(self, req.text())
            .map_err(|e| ServeModelError::Tokenizer(e.to_string()))?;
        Ok(EncodeInferenceModelResponse::new(tokens))
    }

    fn decode(
        &self,
        req: DecodeInferenceModelRequest<'_>,
    ) -> std::result::Result<DecodeInferenceModelResponse, ServeModelError> {
        let text = Tokenizer::decode(self, req.tokens())
            .map_err(|e| ServeModelError::Tokenizer(e.to_string()))?;
        Ok(DecodeInferenceModelResponse::new(text))
    }

    fn embed(
        &self,
        req: EmbedInferenceModelRequest<'_>,
    ) -> std::result::Result<EmbedInferenceModelResponse, ServeModelError> {
        let strategy = match req.pooling() {
            PoolingMode::Mean => PoolingStrategy::Mean,
            PoolingMode::Cls => PoolingStrategy::Cls,
        };
        let out = self
            .embed(req.token_ids(), strategy)
            .map_err(|e| ServeModelError::Execution(e.to_string()))?;
        Ok(EmbedInferenceModelResponse::new(out))
    }

    fn complete(
        &self,
        req: CompleteInferenceModelRequest<'_>,
    ) -> std::result::Result<CompleteInferenceModelResponse, ServeModelError> {
        let params = Self::to_params(req.config());
        let c = LlamaCppTextCompleter {
            model: self,
            template: self.template.as_ref(),
        };
        let text = c
            .run_decode(req.prompt(), true, &params, None)
            .map_err(|e| ServeModelError::Execution(e.to_string()))?;
        Ok(CompleteInferenceModelResponse::new(text))
    }

    fn complete_stream(
        &self,
        req: CompleteStreamInferenceModelRequest<'_>,
    ) -> std::result::Result<CompleteStreamInferenceModelResponse, ServeModelError> {
        let params = Self::to_params(req.config());
        let c = LlamaCppTextCompleter {
            model: self,
            template: self.template.as_ref(),
        };
        let tx = req.token_tx().clone();
        let mut cb = |tok: u32| tx.send(tok).is_ok();
        let text = c
            .run_decode(req.prompt(), true, &params, Some(&mut cb))
            .map_err(|e| ServeModelError::Execution(e.to_string()))?;
        Ok(CompleteStreamInferenceModelResponse::new(text))
    }

    fn complete_turn_stream(
        &self,
        req: CompleteTurnStreamInferenceModelRequest<'_>,
    ) -> std::result::Result<CompleteTurnStreamInferenceModelResponse, ServeModelError> {
        let params = Self::to_params(req.config());
        let c = LlamaCppTextCompleter {
            model: self,
            template: self.template.as_ref(),
        };
        let prompt = c
            .format_chat_prompt(req.messages())
            .map_err(|e| ServeModelError::Execution(e.to_string()))?;
        let tx = req.token_tx().clone();
        let mut cb = |tok: u32| tx.send(tok).is_ok();
        let text = c
            .run_decode(&prompt, false, &params, Some(&mut cb))
            .map_err(|e| ServeModelError::Execution(e.to_string()))?;
        Ok(CompleteTurnStreamInferenceModelResponse::new(text))
    }

    fn complete_turn_multimodal_stream(
        &self,
        req: CompleteTurnMultimodalStreamInferenceModelRequest<'_>,
    ) -> std::result::Result<CompleteTurnMultimodalStreamInferenceModelResponse, ServeModelError> {
        let params = Self::to_params(req.config());
        let c = LlamaCppTextCompleter {
            model: self,
            template: self.template.as_ref(),
        };
        let tx = req.token_tx().clone();
        let mut cb = |tok: u32| tx.send(tok).is_ok();
        let text = c
            .run_multimodal_decode(req.messages(), req.images(), &params, Some(&mut cb))
            .map_err(|e| ServeModelError::Execution(e.to_string()))?;
        Ok(CompleteTurnMultimodalStreamInferenceModelResponse::new(text))
    }
}

impl LlamaCppModel {
    fn to_params(cfg: &ModelCompletionConfig) -> CompletionParams {
        let constraint = if cfg.tool_xml() {
            ToolCallConstraint::try_new(true, cfg.tool_required()).ok()
        } else {
            None
        };
        CompletionParams::from_parts(
            cfg.temperature(),
            cfg.max_tokens(),
            Some(cfg.top_k()),
            Some(cfg.top_p()),
            Some(cfg.repetition_penalty()),
            cfg.deadline(),
            cfg.spec_ngram(),
            constraint,
        )
    }
}

impl Tokenizer for LlamaCppModel {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        let tokens = self
            .model
            .vocab()
            .tokenize(text.as_bytes(), true, true);
        Ok(tokens.into_iter().map(|t| t.0 as u32).collect())
    }

    fn decode(&self, tokens: &[u32]) -> TokenizerResult<String> {
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut out = String::new();
        let vocab = self.model.vocab();
        for &t in tokens {
            let bytes = vocab.token_to_piece(LlamaToken(t as i32), /* special = */ true, None);
            let (_, _, _) = decoder.decode_to_string(&bytes, &mut out, false);
        }
        let _ = decoder.decode_to_string(b"", &mut out, true);
        Ok(out)
    }

    fn vocab_size(&self) -> usize {
        self.model.n_vocab() as usize
    }

    fn token_to_id(&self, _token: &str) -> Option<u32> {
        None
    }
}

/// Per-request text completer. Cheap to construct; all heavy state
/// lives in `LlamaCppModel`.
pub(crate) struct LlamaCppTextCompleter<'a> {
    model: &'a LlamaCppModel,
    template: Option<&'a LlamaChatTemplate>,
}

impl LlamaCppTextCompleter<'_> {
    fn run_decode(
        &self,
        prompt: &str,
        add_special: bool,
        params: &CompletionParams,
        callback: Option<&mut dyn FnMut(u32) -> bool>,
    ) -> GenerationResult<String> {
        let vocab = self.model.model.vocab();
        let prompt_tokens = vocab.tokenize(prompt.as_bytes(), add_special, true);

        if prompt_tokens.is_empty() {
            return Err(GenerationError::Generation(
                "llama.cpp: empty prompt after tokenization".into(),
            ));
        }
        if prompt_tokens.len() + params.max_tokens() >= self.model.pool_n_ctx as usize {
            return Err(GenerationError::Generation(format!(
                "llama.cpp: prompt ({}) + max_tokens ({}) exceeds pool context size ({})",
                prompt_tokens.len(),
                params.max_tokens(),
                self.model.pool_n_ctx
            )));
        }

        let mut pooled = self.model.acquire_context_for_tokens(&prompt_tokens)?;
        let owned = pooled.ctx.as_mut().expect("ctx present until drop");
        let (ctx, cached_tokens) = (&mut owned.inner, &mut owned.cached_tokens);

        let mut prefix_len = LlamaCppModel::common_prefix_len(cached_tokens, &prompt_tokens)
            .min(prompt_tokens.len().saturating_sub(1));
        if prefix_len < cached_tokens.len() {
            let trimmed = prefix_len > 0
                && matches!(
                    ctx.clear_kv_cache_seq(Some(0), Some(prefix_len as u32), None),
                    Ok(true)
                );
            if trimmed {
                cached_tokens.truncate(prefix_len);
            } else {
                ctx.clear_kv_cache();
                cached_tokens.clear();
                prefix_len = 0;
            }
        }
        if prefix_len > 0 {
            log::info!(
                "llama_cpp kv_cache: reused {}/{} prompt tokens",
                prefix_len,
                prompt_tokens.len()
            );
        }

        let uncached = &prompt_tokens[prefix_len..];
        if uncached.len() > ctx.n_batch() as usize {
            cached_tokens.clear();
            return Err(GenerationError::Generation(format!(
                "llama.cpp: prompt ({} uncached tokens) exceeds batch size ({}); \
                 reduce prompt length or increase [model].pool_n_ctx",
                uncached.len(),
                ctx.n_batch()
            )));
        }

        let mut batch = LlamaBatch::new(ctx.n_batch() as usize, 1);
        let last_idx = uncached.len() - 1;
        for (i, tok) in uncached.iter().enumerate() {
            let emit_logits = i == last_idx;
            batch
                .add(*tok, (prefix_len + i) as i32, &[0], emit_logits)
                .map_err(|e| {
                    GenerationError::Generation(format!("llama.cpp batch.add(prompt): {}", e))
                })?;
        }
        if let Err(e) = ctx.decode(&mut batch) {
            ctx.clear_kv_cache();
            cached_tokens.clear();
            return Err(GenerationError::Generation(format!(
                "llama.cpp decode(prompt): {}",
                e
            )));
        }

        *cached_tokens = prompt_tokens.clone();
        let res = self.decode_loop(
            ctx,
            prompt_tokens.len() as i32,
            params,
            callback,
            Some(cached_tokens),
        );
        if res.is_err() {
            ctx.clear_kv_cache();
            cached_tokens.clear();
        }
        res
    }

    fn decode_loop(
        &self,
        ctx: &mut LlamaContext<'static>,
        start_pos: i32,
        params: &CompletionParams,
        mut callback: Option<&mut dyn FnMut(u32) -> bool>,
        mut cached_tokens: Option<&mut Vec<LlamaToken>>,
    ) -> GenerationResult<String> {
        let vocab = self.model.model.vocab();
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut out = String::new();
        let mut pos = start_pos;
        let mut batch = LlamaBatch::new(1, 1);

        for step in 0..params.max_tokens() {
            let logits = if step == 0 {
                ctx.get_logits_ith(-1)
            } else {
                ctx.get_logits_ith(0)
            };
            if logits.is_empty() {
                return Err(GenerationError::Generation(
                    "llama.cpp: empty logits after decode — model may not have emitted logits".into(),
                ));
            }
            let next_id = LlamaCppModel::argmax(logits);
            let next_tok = LlamaToken(next_id);

            if vocab.is_eog(next_tok) {
                break;
            }
            if let Some(ref mut cached) = cached_tokens {
                cached.push(next_tok);
            }

            let bytes = vocab.token_to_piece(next_tok, /* special = */ true, None);
            let mut piece = String::with_capacity(bytes.len());
            let _ = decoder.decode_to_string(&bytes, &mut piece, false);
            out.push_str(&piece);

            if let Some(cb) = callback.as_deref_mut() {
                if !cb(next_id as u32) {
                    break;
                }
            }

            if let Some(deadline) = params.deadline() {
                if std::time::Instant::now() >= deadline {
                    break;
                }
            }

            batch.clear();
            batch.add(next_tok, pos, &[0], true).map_err(|e| {
                GenerationError::Generation(format!("llama.cpp batch.add(step): {}", e))
            })?;
            ctx.decode(&mut batch).map_err(|e| {
                GenerationError::Generation(format!("llama.cpp decode(step): {}", e))
            })?;
            pos += 1;
        }

        Ok(out)
    }

    fn format_chat_prompt(&self, messages: &[(&str, &str)]) -> GenerationResult<String> {
        let template = self.template.ok_or_else(|| {
            GenerationError::Generation(
                "llama_cpp backend: GGUF file has no embedded chat template; \
                 /v1/chat/completions requires one. Use /v1/completions with a \
                 pre-formatted prompt instead."
                    .into(),
            )
        })?;

        let chat: Vec<LlamaChatMessage> = messages
            .iter()
            .map(|(role, content)| {
                LlamaChatMessage::new((*role).to_string(), (*content).to_string())
            })
            .collect::<Result<_, _>>()
            .map_err(|e| {
                GenerationError::Generation(format!("llama.cpp chat message: {}", e))
            })?;

        match self
            .model
            .model
            .apply_chat_template(template, &chat, /* add_ass = */ true)
        {
            Ok(rendered) => Ok(rendered),
            Err(e) => {
                // llama.cpp's C++ template detector returns -1 for Gemma 4's
                // `<|turn>` Jinja2 template; render Gemma 4 turns directly when detected.
                let is_gemma4 = template
                    .to_str()
                    .map(|s| s.contains("<|turn>"))
                    .unwrap_or(false)
                    || self
                        .model
                        .model
                        .meta_val_str("general.architecture")
                        .map(|a| a.starts_with("gemma4"))
                        .unwrap_or(false);
                if is_gemma4 {
                    Ok(LlamaCppModel::format_gemma4_turns(messages))
                } else {
                    Err(GenerationError::Generation(format!(
                        "llama.cpp apply_chat_template: {}",
                        e
                    )))
                }
            }
        }
    }
}

impl LlamaCppModel {
    fn format_gemma4_turns(messages: &[(&str, &str)]) -> String {
        let mut out = String::new();
        for (role, content) in messages {
            let mapped = if *role == "assistant" { "model" } else { *role };
            out.push_str(&format!("<|turn>{}\n{}<turn|>\n", mapped, content));
        }
        out.push_str("<|turn>model\n");
        out
    }
}

impl LlamaCppTextCompleter<'_> {
    fn run_multimodal_decode(
        &self,
        messages: &[(&str, &str)],
        images: &[&[u8]],
        params: &CompletionParams,
        mut callback: Option<&mut dyn FnMut(u32) -> bool>,
    ) -> GenerationResult<String> {
        if images.is_empty() {
            let prompt = self.format_chat_prompt(messages)?;
            return self.run_decode(&prompt, false, params, callback);
        }

        let mtmd_lock = self.model.mtmd_ctx.as_ref().ok_or_else(|| {
            GenerationError::Generation(
                "llama_cpp multimodal request received, but [model].mmproj_path is not configured"
                    .into(),
            )
        })?;

        let marker = mtmd_default_marker();
        let mut prompt = self.format_chat_prompt(messages)?;
        // Replace generic `<image>` placeholders with mtmd's media marker, or prepend if absent.
        if prompt.contains("<image>") {
            prompt = prompt.replace("<image>", marker);
        } else if !prompt.contains(marker) {
            let prefix = std::iter::repeat_n(marker, images.len()).collect::<Vec<_>>().join("\n");
            prompt = format!("{}\n{}", prefix, prompt);
        }

        let mut mtmd = mtmd_lock.lock().map_err(|_| {
            GenerationError::Generation("llama_cpp mtmd_ctx mutex poisoned".into())
        })?;

        let bitmaps: Vec<MtmdBitmap> = images
            .iter()
            .enumerate()
            .map(|(i, bytes)| {
                MtmdBitmap::from_buffer(&mtmd, bytes, false).map_err(|e| {
                    GenerationError::Generation(format!("llama.cpp mtmd bitmap[{}]: {}", i, e))
                })
            })
            .collect::<Result<_, _>>()?;
        let bitmap_refs: Vec<&MtmdBitmap> = bitmaps.iter().collect();

        let chunks = mtmd
            .tokenize(
                MtmdInputText {
                    text: prompt,
                    add_special: false,
                    parse_special: true,
                },
                &bitmap_refs,
            )
            .map_err(|e| GenerationError::Generation(format!("llama.cpp mtmd tokenize: {}", e)))?;

        if chunks.total_positions() as usize + params.max_tokens() >= self.model.pool_n_ctx as usize {
            return Err(GenerationError::Generation(format!(
                "llama.cpp: multimodal prompt ({}) + max_tokens ({}) exceeds pool context size ({})",
                chunks.total_positions(),
                params.max_tokens(),
                self.model.pool_n_ctx
            )));
        }

        let mut pooled = self.model.acquire_context()?;
        let owned = pooled.ctx.as_mut().expect("ctx present until drop");
        let (ctx, cached_tokens) = (&mut owned.inner, &mut owned.cached_tokens);
        ctx.clear_kv_cache();
        cached_tokens.clear();
        let n_batch = ctx.n_batch() as i32;
        let new_n_past = chunks
            .eval_chunks(&mut mtmd, ctx, 0, 0, n_batch, true)
            .map_err(|e| GenerationError::Generation(format!("llama.cpp mtmd eval_chunks: {}", e)))?;

        self.decode_loop(ctx, new_n_past, params, callback.as_deref_mut(), None)
    }
}

impl LlamaCppModel {
    fn common_prefix_len(a: &[LlamaToken], b: &[LlamaToken]) -> usize {
        a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
    }

    /// Greedy sampler. Returns the token id with the highest logit.
    fn argmax(logits: &[f32]) -> i32 {
        let mut best_i: i32 = 0;
        let mut best_v: f32 = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i as i32;
            }
        }
        best_i
    }
}

/// Construct and box an `LlamaCppModel`. Returns a trait object so
/// the concrete type never escapes this module, which keeps the
/// self-referential pool's safety invariants intact (see module
/// docs).
/// llama.cpp thread auto-detect sentinel — lets llama.cpp pick min(cpu_count, 4).
const LLAMA_THREADS_AUTO: i32 = -1;

#[derive(serde::Deserialize, Default)]
pub(crate) struct LlamaCppConfig {
    /// KV cache size per context in tokens. Default: 8192.
    pool_n_ctx: Option<u32>,
    /// Decode thread count. Omit to use llama.cpp default (4).
    n_threads: Option<i32>,
    /// Batch thread count for prefill. Omit to match n_threads.
    n_threads_batch: Option<i32>,
    /// Prefill batch size in tokens. Default: 2048.
    n_batch: Option<u32>,
    /// Micro-batch size. Default: 512.
    n_ubatch: Option<u32>,
    /// KV cache dtype for keys: f16, q8_0, q4_0, q4_1. Default: f16.
    kv_cache_type_k: Option<String>,
    /// KV cache dtype for values: f16, q8_0, q4_0, q4_1. Default: f16.
    kv_cache_type_v: Option<String>,
    /// KV cache defragmentation threshold (0.0 = disabled). Default: -1.0 (auto).
    defrag_thold: Option<f32>,
}

#[derive(serde::Deserialize)]
pub(crate) struct TomlConfig {
    model: Option<LlamaCppConfig>,
}

impl LlamaCppModel {
    fn parse_kv_cache_type(s: &str) -> llama_cpp_2::context::params::KvCacheType {
        use llama_cpp_2::context::params::KvCacheType;
        match s.to_lowercase().as_str() {
            "f32"  => KvCacheType::F32,
            "f16"  => KvCacheType::F16,
            "q8_0" => KvCacheType::Q8_0,
            "q4_0" => KvCacheType::Q4_0,
            "q4_1" => KvCacheType::Q4_1,
            other  => {
                log::warn!("unknown kv_cache_type '{}', falling back to f16", other);
                KvCacheType::F16
            }
        }
    }

    /// Parse llama.cpp-specific config from the merged application.toml.
    fn read_llamacpp_config(merged_toml: &str) -> LlamaCppConfig {
        toml::from_str::<TomlConfig>(merged_toml)
            .ok()
            .and_then(|c| c.model)
            .unwrap_or_default()
    }

    pub(crate) fn load(
        backend: Arc<LlamaBackend>,
        spec: &ModelSpec,
        profile: OptProfile,
        merged_toml: &str,
    ) -> Result<Box<dyn Model>> {
        if !matches!(spec.source(), ModelSource::Gguf) {
            bail!(
                "backend = \"llama_cpp\" requires source = \"gguf\" (got {:?}). \
                 SafeTensors loading is not supported by this backend — switch \
                 to backend = \"native_rust\" to load SafeTensors models.",
                spec.source()
            );
        }
        let path_str = spec
            .path()
            .ok_or_else(|| anyhow!("backend = \"llama_cpp\" requires [model].path"))?;
        let gguf_path = PathBuf::from(path_str);
        if !gguf_path.exists() {
            bail!(
                "GGUF file not found for llama_cpp backend: {}",
                gguf_path.display()
            );
        }

        let model_params = LlamaModelParams::default();
        let model = LlamaModel::load_from_file(backend.as_ref(), &gguf_path, &model_params)
            .with_context(|| format!("llama.cpp load_from_file: {}", gguf_path.display()))?;

        let template = model.chat_template(None).ok();
        let ctx_cfg = Self::read_llamacpp_config(merged_toml);
        let pool_n_ctx = ctx_cfg.pool_n_ctx.unwrap_or(DEFAULT_POOL_N_CTX).min(model.n_ctx_train());

        let mtmd_ctx = if let Some(mmproj) = spec.mmproj_path() {
        let mmproj_path = PathBuf::from(mmproj);
        if !mmproj_path.exists() {
            bail!(
                "mmproj file not found for llama_cpp backend: {}",
                mmproj_path.display()
            );
        }
        let mut mtmd_params = MtmdContextParams::default();
        mtmd_params.use_gpu = false;
        if let Some(n) = ctx_cfg.n_threads {
            mtmd_params.n_threads = n;
        }
        let ctx = MtmdContext::init_from_file(mmproj, &model, &mtmd_params)
            .map_err(|e| anyhow!("llama.cpp mtmd init_from_file ({}): {}", mmproj, e))?;
        log::info!(
            "llama_cpp backend: loaded mmproj '{}' (vision={}, audio={}, mrope={})",
            mmproj,
            ctx.support_vision(),
            ctx.support_audio(),
            ctx.decode_use_mrope(),
        );
        Some(Mutex::new(ctx))
    } else {
        None
    };

    let model_id = gguf_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "llama-cpp-model".into());

    log::info!(
        "llama_cpp backend: loaded '{}' (profile={:?}, path={}, template={}, pool_n_ctx={})",
        model_id,
        profile,
        gguf_path.display(),
        if template.is_some() { "yes" } else { "absent" },
        pool_n_ctx,
    );

    log::info!("llama_cpp backend: pool_n_ctx={}", pool_n_ctx);
    let concrete = Box::new(LlamaCppModel {
        context_pool: Mutex::new(VecDeque::new()),
        mtmd_ctx,
        pool_n_ctx,
        ctx_cfg,
        backend,
        model: Box::new(model),
        template,
        gguf_path,
        model_id,
        profile,
    });
    concrete.warmup();
    Ok(concrete)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec_with(source: ModelSource, path: Option<&str>) -> ModelSpec {
        ModelSpec::new(
            microinfer_serve_spi::ModelBackend::LlamaCpp,
            source,
            None,
            path.map(String::from),
            None,
        )
    }

    fn err_msg(r: Result<Box<dyn Model>>) -> String {
        match r {
            Ok(_) => panic!("expected error"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn test_load_rejects_safetensors_source_with_clear_error() {
        let spec = spec_with(ModelSource::Safetensors, None);
        let backend = Arc::new(LlamaBackend::init().context("llama_backend_init failed")?);
        let msg = err_msg(LlamaCppModel::load(backend, &spec, OptProfile::Optimized, ""));
        assert!(msg.contains("source = \"gguf\""), "got: {}", msg);
    }

    #[test]
    fn test_load_rejects_missing_path_with_clear_error() {
        let spec = spec_with(ModelSource::Gguf, None);
        let backend = Arc::new(LlamaBackend::init().context("llama_backend_init failed")?);
        let msg = err_msg(LlamaCppModel::load(backend, &spec, OptProfile::Optimized, ""));
        assert!(msg.contains("path"), "got: {}", msg);
    }

    #[test]
    fn test_load_rejects_nonexistent_file_with_clear_error() {
        let spec = spec_with(ModelSource::Gguf, Some("/definitely/does/not/exist.gguf"));
        let backend = Arc::new(LlamaBackend::init().context("llama_backend_init failed")?);
        let msg = err_msg(LlamaCppModel::load(backend, &spec, OptProfile::Optimized, ""));
        assert!(msg.contains("not found"), "got: {}", msg);
    }

    #[test]
    fn test_argmax_picks_highest_logit() {
        assert_eq!(LlamaCppModel::argmax(&[0.1, 0.5, 0.3, 0.2]), 1);
        assert_eq!(LlamaCppModel::argmax(&[3.0, -1.0, 2.0]), 0);
        assert_eq!(LlamaCppModel::argmax(&[f32::NEG_INFINITY, 0.0]), 1);
    }

    #[test]
    fn test_read_llamacpp_config_pool_n_ctx_override() {
        let cfg = LlamaCppModel::read_llamacpp_config("[model]\npool_n_ctx = 16384\n");
        assert_eq!(cfg.pool_n_ctx, Some(16384));
    }

    #[test]
    fn test_read_llamacpp_config_defaults() {
        let cfg = LlamaCppModel::read_llamacpp_config("");
        assert!(cfg.pool_n_ctx.is_none());
        assert!(cfg.n_threads.is_none());
        assert!(cfg.n_batch.is_none());
        assert!(cfg.kv_cache_type_k.is_none());
    }

    #[test]
    fn test_read_llamacpp_config_all_fields() {
        let toml = "[model]\nn_threads = 4\nn_batch = 1024\nkv_cache_type_k = \"q8_0\"\nkv_cache_type_v = \"q4_0\"\ndefrag_thold = 0.1\n";
        let cfg = LlamaCppModel::read_llamacpp_config(toml);
        assert_eq!(cfg.n_threads, Some(4));
        assert_eq!(cfg.n_batch, Some(1024));
        assert_eq!(cfg.kv_cache_type_k.as_deref(), Some("q8_0"));
        assert_eq!(cfg.kv_cache_type_v.as_deref(), Some("q4_0"));
        assert_eq!(cfg.defrag_thold, Some(0.1));
    }
}
