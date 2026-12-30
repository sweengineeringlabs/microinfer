use std::time::Instant;

use llmodel_model_api::{
    CloseSessionModelEngineRequest, CreateSessionModelEngineRequest, DecodeModelEngineRequest,
    DraftNgramModelEngineRequest, EncodeModelEngineRequest, ForwardLogitsModelEngineRequest,
    ForwardMultimodalModelEngineRequest, LookupTokenModelEngineRequest, ModelEngine,
    RestorePrefixModelEngineRequest, SessionHandle, SnapshotPrefixModelEngineRequest,
    TruncateSessionModelEngineRequest,
};

use microinfer_generation_api::{CompletionParams, GenerationError, GenerationResult, ToolCallConstraint};
use microinfer_prefix_cache_api::{
    PrefixCache, StorePrefixCacheRequest, TakeLongestPrefixPrefixCacheRequest,
};

use microinfer_generation_api::PrefixCacheEntry;
use super::{SamplingBuffer, TemplateSegment};

/// High-level generator combining a [`ModelEngine`] and sampling parameters.
///
/// Supports greedy/sampling generation, streaming output, multi-turn prefix caching,
/// speculative N-gram decoding, multimodal vision+text prefill, and chat templates.
pub struct Generator<'a, M: ModelEngine + Sync + ?Sized, C: PrefixCache<PrefixCacheEntry> + Clone> {
    engine: &'a M,
    vocab_size: usize,
    max_seq_len: usize,
    temperature: f32,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    chat_template: Option<String>,
    deadline: Option<Instant>,
    context_len_override: Option<usize>,
    use_buffered_sampling: bool,
    speculative_ngram: Option<(usize, usize)>,
    prefix_cache: Option<C>,
    tool_constraint: Option<ToolCallConstraint>,
}

impl<'a, M: ModelEngine + Sync + ?Sized, C: PrefixCache<PrefixCacheEntry> + Clone> Generator<'a, M, C> {
    pub fn new(
        engine: &'a M,
        vocab_size: usize,
        max_seq_len: usize,
        temperature: f32,
    ) -> Self {
        Self {
            engine,
            vocab_size,
            max_seq_len,
            temperature,
            eos_token_id: None,
            bos_token_id: None,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            chat_template: None,
            deadline: None,
            context_len_override: None,
            use_buffered_sampling: true,
            speculative_ngram: None,
            prefix_cache: None,
            tool_constraint: None,
        }
    }

    /// Construct a generator with explicit initial configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn from_config(
        engine: &'a M,
        vocab_size: usize,
        max_seq_len: usize,
        temperature: f32,
        eos_token_id: Option<u32>,
        bos_token_id: Option<u32>,
        chat_template: Option<String>,
        context_len_override: Option<usize>,
        prefix_cache: Option<C>,
    ) -> Self {
        Self {
            engine,
            vocab_size,
            max_seq_len,
            temperature,
            eos_token_id,
            bos_token_id,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            chat_template,
            deadline: None,
            context_len_override,
            use_buffered_sampling: true,
            speculative_ngram: None,
            prefix_cache,
            tool_constraint: None,
        }
    }

    /// Return a copy configured with per-request [CompletionParams].
    pub fn configured(&self, params: &CompletionParams) -> Self {
        Self {
            engine: self.engine,
            vocab_size: self.vocab_size,
            max_seq_len: self.max_seq_len,
            temperature: params.temperature(),
            eos_token_id: self.eos_token_id,
            bos_token_id: self.bos_token_id,
            top_k: params.top_k(),
            top_p: params.top_p(),
            repetition_penalty: params.repetition_penalty(),
            chat_template: self.chat_template.clone(),
            deadline: params.deadline(),
            context_len_override: self.context_len_override,
            use_buffered_sampling: self.use_buffered_sampling,
            speculative_ngram: params.spec_ngram().map(|n| (n.max(1), 4)),
            prefix_cache: self.prefix_cache.clone(),
            tool_constraint: params.tool_constraint().cloned(),
        }
    }

    fn encode_text(&self, text: &str) -> GenerationResult<Vec<u32>> {
        self.engine
            .encode(EncodeModelEngineRequest::new(text))
            .map(|r| r.token_ids().to_vec())
            .map_err(|e| GenerationError::Backend(Box::new(e)))
    }

    fn decode_tokens(&self, tokens: &[u32]) -> GenerationResult<String> {
        self.engine
            .decode(DecodeModelEngineRequest::new(tokens))
            .map(|r| r.text().to_owned())
            .map_err(|e| GenerationError::Backend(Box::new(e)))
    }

    fn lookup_token(&self, token: &str) -> Option<u32> {
        self.engine
            .lookup_token(LookupTokenModelEngineRequest::new(token))
            .ok()
            .and_then(|r| r.token_id())
    }

    fn effective_max_seq(&self) -> usize {
        match self.context_len_override {
            Some(n) => n.min(self.max_seq_len),
            None => self.max_seq_len,
        }
    }

    fn create_session(&self, batch_size: usize) -> GenerationResult<SessionHandle> {
        self.engine
            .create_session(CreateSessionModelEngineRequest::new(
                self.effective_max_seq(),
                batch_size,
            ))
            .map(|r| r.session())
            .map_err(|e| GenerationError::Backend(Box::new(e)))
    }

    fn close_session(&self, session: SessionHandle) {
        let _ = self
            .engine
            .close_session(CloseSessionModelEngineRequest::new(session));
    }

    /// Encode a prompt, applying the chat template if configured.
    fn encode_prompt(&self, prompt: &str) -> GenerationResult<Vec<u32>> {
        let template = match self.chat_template {
            Some(ref tmpl) => tmpl,
            None => return self.encode_text(prompt),
        };

        let segments = Self::build_template_segments(prompt, template);

        let mut token_ids = Vec::new();
        let mut all_resolved = true;

        for seg in &segments {
            match seg {
                TemplateSegment::Special(tok) => {
                    if let Some(id) = self.lookup_token(tok) {
                        token_ids.push(id);
                    } else {
                        all_resolved = false;
                        break;
                    }
                }
                TemplateSegment::SpecialId(id) => {
                    token_ids.push(*id);
                }
                TemplateSegment::Text(text) => {
                    if !text.is_empty() {
                        let ids = self.encode_text(text)?;
                        token_ids.extend(ids);
                    }
                }
            }
        }

        if all_resolved {
            return Ok(token_ids);
        }

        let formatted: String = segments
            .iter()
            .map(|seg| match seg {
                TemplateSegment::Special(s) => s.as_str(),
                TemplateSegment::SpecialId(_) => "",
                TemplateSegment::Text(t) => t.as_str(),
            })
            .collect();
        self.encode_text(&formatted)
    }

    /// Full sampling pipeline: rep_penalty -> temperature -> top_k -> top_p -> categorical/argmax.
    fn sample_token(
        &self,
        logits: &[f32],
        past_tokens: &[u32],
        buf_logits: &mut Vec<f32>,
        sort_buf: &mut Vec<(f32, usize)>,
    ) -> u32 {
        if self.temperature < 1e-7 {
            return SamplingBuffer::argmax(logits);
        }

        if self.use_buffered_sampling {
            buf_logits.clear();
            buf_logits.extend_from_slice(logits);
            if let Some(penalty) = self.repetition_penalty {
                SamplingBuffer::apply_repetition_penalty(buf_logits, past_tokens, penalty);
            }
            for v in buf_logits.iter_mut() {
                *v /= self.temperature;
            }
            if let Some(k) = self.top_k {
                SamplingBuffer::apply_top_k(buf_logits, k);
            }
            if let Some(p) = self.top_p {
                SamplingBuffer::apply_top_p_buffered(buf_logits, p, sort_buf);
            }
            let mut rng = rand::thread_rng();
            SamplingBuffer::sample_categorical(buf_logits, &mut rng)
        } else {
            thread_local! {
                static SAMPLE_LOGITS_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            SAMPLE_LOGITS_SCRATCH.with(|cell| {
                let mut logits_copy = cell.borrow_mut();
                logits_copy.clear();
                logits_copy.extend_from_slice(logits);
                if let Some(penalty) = self.repetition_penalty {
                    SamplingBuffer::apply_repetition_penalty(&mut logits_copy, past_tokens, penalty);
                }
                for v in logits_copy.iter_mut() {
                    *v /= self.temperature;
                }
                if let Some(k) = self.top_k {
                    SamplingBuffer::apply_top_k(&mut logits_copy, k);
                }
                if let Some(p) = self.top_p {
                    SamplingBuffer::apply_top_p(&mut logits_copy, p);
                }
                let mut rng = rand::thread_rng();
                SamplingBuffer::sample_categorical(&logits_copy, &mut rng)
            })
        }
    }

    fn prefill(&self, tokens: &[u32], session: SessionHandle) -> GenerationResult<(Vec<f32>, usize)> {
        let resp = self
            .engine
            .forward_logits(ForwardLogitsModelEngineRequest::new(
                tokens,
                1,
                Some(session),
                true,
            ))
            .map_err(|e| GenerationError::Backend(Box::new(e)))?;
        let logits_data = resp.logits();
        let start = logits_data.len().saturating_sub(self.vocab_size);
        Ok((logits_data[start..].to_vec(), resp.cache_len()))
    }

    fn decode_step_into(
        &self,
        token: u32,
        session: SessionHandle,
        out_logits: &mut Vec<f32>,
    ) -> GenerationResult<usize> {
        self.engine
            .forward_logits_into(
                ForwardLogitsModelEngineRequest::new(&[token], 1, Some(session), false),
                out_logits,
            )
            .map_err(|e| GenerationError::Backend(Box::new(e)))
    }

    fn decode_step(
        &self,
        token: u32,
        session: SessionHandle,
    ) -> GenerationResult<llmodel_model_api::ForwardLogitsModelEngineResponse> {
        self.engine
            .forward_logits(ForwardLogitsModelEngineRequest::new(
                &[token],
                1,
                Some(session),
                false,
            ))
            .map_err(|e| GenerationError::Backend(Box::new(e)))
    }

    fn validate_params(&self) -> GenerationResult<()> {
        if self.temperature < 0.0 {
            return Err(GenerationError::Generation(format!(
                "temperature must be >= 0.0, got {}",
                self.temperature
            )));
        }
        if let Some(k) = self.top_k {
            if k == 0 {
                return Err(GenerationError::Generation("top_k must be > 0".into()));
            }
        }
        if let Some(p) = self.top_p {
            if p <= 0.0 || p > 1.0 {
                return Err(GenerationError::Generation(format!(
                    "top_p must be in (0.0, 1.0], got {}",
                    p
                )));
            }
        }
        if let Some(rp) = self.repetition_penalty {
            if rp <= 0.0 {
                return Err(GenerationError::Generation(format!(
                    "repetition_penalty must be > 0.0, got {}",
                    rp
                )));
            }
        }
        Ok(())
    }

    fn check_deadline(&self) -> GenerationResult<()> {
        if let Some(deadline) = self.deadline {
            if Instant::now() >= deadline {
                return Err(GenerationError::Generation(
                    "generation deadline exceeded".into(),
                ));
            }
        }
        Ok(())
    }

    /// Generate text from a prompt. Returns the full output (prompt + generated).
    pub fn generate(&self, prompt: &str, max_tokens: usize) -> GenerationResult<String> {
        self.validate_params()?;
        let mut tokens = self.encode_prompt(prompt)?;
        if let Some(bos) = self.bos_token_id {
            tokens.insert(0, bos);
        }
        let session = self.create_session(1)?;
        let res = self.run_generate(&mut tokens, max_tokens, session);
        self.close_session(session);
        res
    }

    fn run_generate(
        &self,
        tokens: &mut Vec<u32>,
        max_tokens: usize,
        session: SessionHandle,
    ) -> GenerationResult<String> {
        let mut buf_logits: Vec<f32> = Vec::with_capacity(self.vocab_size);
        let mut sort_buf: Vec<(f32, usize)> = Vec::with_capacity(self.vocab_size);

        let _t_prefill = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
        let (last_logits, mut cache_len) = self.prefill(tokens, session)?;
        if let Some(t) = _t_prefill {
            tracing::debug!("[perf] generator::prefill tokens={} {:.3}ms", tokens.len(), t.elapsed().as_secs_f64() * 1000.0);
        }

        let _t_sample = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
        let mut next_token = self.sample_token(&last_logits, tokens, &mut buf_logits, &mut sort_buf);
        if let Some(t) = _t_sample {
            tracing::debug!("[perf] generator::sample {:.3}ms", t.elapsed().as_secs_f64() * 1000.0);
        }

        if let Some(eos) = self.eos_token_id {
            if next_token == eos {
                return self.decode_tokens(tokens);
            }
        }
        tokens.push(next_token);

        if let Some((ngram_size, draft_k)) = self.speculative_ngram {
            if self.temperature < 1e-7 && self.repetition_penalty.is_none() && max_tokens > 1 {
                self.decode_speculative_greedy(
                    tokens,
                    next_token,
                    max_tokens,
                    ngram_size,
                    draft_k,
                    session,
                    cache_len,
                )?;
                return self.decode_tokens(tokens);
            }
        }

        let mut step_logits: Vec<f32> = Vec::with_capacity(self.vocab_size);
        for _ in 1..max_tokens {
            self.check_deadline()?;
            let _t_step = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };

            let _t_model = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
            cache_len = self.decode_step_into(next_token, session, &mut step_logits)?;
            let _ = cache_len;
            let model_ms = _t_model.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            let _t_s = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
            next_token = self.sample_token(&step_logits, tokens, &mut buf_logits, &mut sort_buf);
            let sample_ms = _t_s.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            if let Some(t) = _t_step {
                tracing::debug!(
                    "[perf] generator::decode_step token={} model={:.3}ms sample={:.3}ms total={:.3}ms",
                    tokens.len(), model_ms, sample_ms, t.elapsed().as_secs_f64() * 1000.0
                );
            }

            if let Some(eos) = self.eos_token_id {
                if next_token == eos {
                    break;
                }
            }
            tokens.push(next_token);
        }

        self.decode_tokens(tokens)
    }

    /// Generate with a streaming callback. The callback receives each new token ID
    /// and returns `true` to continue or `false` to stop early.
    pub fn generate_stream<F: FnMut(u32) -> bool>(
        &self,
        prompt: &str,
        max_tokens: usize,
        callback: F,
    ) -> GenerationResult<String> {
        self.validate_params()?;
        let mut tokens = self.encode_prompt(prompt)?;
        if let Some(bos) = self.bos_token_id {
            tokens.insert(0, bos);
        }
        let session = self.create_session(1)?;
        let res = self.run_generate_stream(&mut tokens, max_tokens, session, callback);
        self.close_session(session);
        res
    }

    fn run_generate_stream<F: FnMut(u32) -> bool>(
        &self,
        tokens: &mut Vec<u32>,
        max_tokens: usize,
        session: SessionHandle,
        mut callback: F,
    ) -> GenerationResult<String> {
        let mut buf_logits: Vec<f32> = Vec::with_capacity(self.vocab_size);
        let mut sort_buf: Vec<(f32, usize)> = Vec::with_capacity(self.vocab_size);

        let _t_prefill = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
        let (last_logits, _) = self.prefill(tokens, session)?;
        if let Some(t) = _t_prefill {
            tracing::debug!("[perf] generator::prefill tokens={} {:.3}ms", tokens.len(), t.elapsed().as_secs_f64() * 1000.0);
        }

        let _t_sample = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
        let mut next_token = self.sample_token(&last_logits, tokens, &mut buf_logits, &mut sort_buf);
        if let Some(t) = _t_sample {
            tracing::debug!("[perf] generator::sample {:.3}ms", t.elapsed().as_secs_f64() * 1000.0);
        }

        if let Some(eos) = self.eos_token_id {
            if next_token == eos {
                return self.decode_tokens(tokens);
            }
        }
        tokens.push(next_token);
        if !callback(next_token) {
            return self.decode_tokens(tokens);
        }

        let mut step_logits: Vec<f32> = Vec::with_capacity(self.vocab_size);
        for _ in 1..max_tokens {
            self.check_deadline()?;
            let _t_step = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };

            let _t_model = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
            let _ = self.decode_step_into(next_token, session, &mut step_logits)?;
            let model_ms = _t_model.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            let _t_s = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
            next_token = self.sample_token(&step_logits, tokens, &mut buf_logits, &mut sort_buf);
            let sample_ms = _t_s.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            if let Some(t) = _t_step {
                tracing::debug!(
                    "[perf] generator::decode_step token={} model={:.3}ms sample={:.3}ms total={:.3}ms",
                    tokens.len(), model_ms, sample_ms, t.elapsed().as_secs_f64() * 1000.0
                );
            }

            if let Some(eos) = self.eos_token_id {
                if next_token == eos {
                    break;
                }
            }
            tokens.push(next_token);
            if !callback(next_token) {
                break;
            }
        }

        self.decode_tokens(tokens)
    }

    /// Greedy prompt-lookup n-gram speculative decode loop.
    #[allow(clippy::too_many_arguments)]
    fn decode_speculative_greedy(
        &self,
        tokens: &mut Vec<u32>,
        mut next_token: u32,
        max_tokens: usize,
        ngram_size: usize,
        draft_k: usize,
        session: SessionHandle,
        mut cache_len: usize,
    ) -> GenerationResult<()> {
        let vocab_size = self.vocab_size;
        let max_seq = self.effective_max_seq();
        let mut generated = 1usize;

        let mut draft = Vec::with_capacity(draft_k);
        let mut batch_ids = Vec::with_capacity(1 + draft_k);
        while generated < max_tokens {
            self.check_deadline()?;
            let remaining = max_tokens - generated;
            let room = max_seq.saturating_sub(cache_len + 1);
            let k_cap = draft_k.min(remaining.saturating_sub(1)).min(room);
            draft.clear();
            if k_cap > 0 {
                let drafted = self
                    .engine
                    .draft_ngram(DraftNgramModelEngineRequest::new(tokens, ngram_size, k_cap))
                    .map_err(|e| GenerationError::Backend(Box::new(e)))?;
                draft.extend_from_slice(drafted.draft_tokens());
            }

            if draft.is_empty() {
                let resp = self.decode_step(next_token, session)?;
                cache_len = resp.cache_len();
                next_token = SamplingBuffer::argmax(resp.logits());
                if self.eos_token_id == Some(next_token) {
                    break;
                }
                tokens.push(next_token);
                generated += 1;
                continue;
            }

            let m = draft.len();
            let base_cache_len = cache_len;
            batch_ids.clear();
            batch_ids.push(next_token);
            batch_ids.extend_from_slice(&draft);

            let resp = self
                .engine
                .forward_logits(ForwardLogitsModelEngineRequest::new(
                    &batch_ids,
                    1,
                    Some(session),
                    false,
                ))
                .map_err(|e| GenerationError::Backend(Box::new(e)))?;
            let resp_cache_len = resp.cache_len();
            let logits_data = resp.logits();

            let (new_cache_len, new_next, rejected, hit_eos) = self.verify_speculative_draft(
                session,
                base_cache_len,
                resp_cache_len,
                &draft,
                logits_data,
                vocab_size,
                max_tokens,
                tokens,
                &mut generated,
                next_token,
            )?;
            cache_len = new_cache_len;
            next_token = new_next;

            if hit_eos {
                break;
            }

            if !rejected && generated < max_tokens {
                let bonus_slice = &logits_data[m * vocab_size..(m + 1) * vocab_size];
                let bonus = SamplingBuffer::argmax(bonus_slice);
                if self.eos_token_id == Some(bonus) {
                    break;
                }
                tokens.push(bonus);
                next_token = bonus;
                generated += 1;
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_speculative_draft(
        &self,
        session: SessionHandle,
        base_cache_len: usize,
        mut cache_len: usize,
        draft: &[u32],
        logits_data: &[f32],
        vocab_size: usize,
        max_tokens: usize,
        tokens: &mut Vec<u32>,
        generated: &mut usize,
        mut next_token: u32,
    ) -> GenerationResult<(usize, u32, bool, bool)> {
        let mut rejected = false;
        let mut hit_eos = false;
        for (i, &drafted) in draft.iter().enumerate() {
            let slice = &logits_data[i * vocab_size..(i + 1) * vocab_size];
            let pred = SamplingBuffer::argmax(slice);
            if pred == drafted {
                if self.eos_token_id == Some(pred) {
                    cache_len = self
                        .engine
                        .truncate_session(TruncateSessionModelEngineRequest::new(
                            session,
                            base_cache_len + 1 + i,
                        ))
                        .map_err(|e| GenerationError::Backend(Box::new(e)))?
                        .current_len();
                    hit_eos = true;
                    break;
                }
                tokens.push(pred);
                *generated += 1;
                if *generated >= max_tokens {
                    cache_len = self
                        .engine
                        .truncate_session(TruncateSessionModelEngineRequest::new(
                            session,
                            base_cache_len + 1 + i,
                        ))
                        .map_err(|e| GenerationError::Backend(Box::new(e)))?
                        .current_len();
                    hit_eos = true;
                    break;
                }
            } else {
                cache_len = self
                    .engine
                    .truncate_session(TruncateSessionModelEngineRequest::new(
                        session,
                        base_cache_len + 1 + i,
                    ))
                    .map_err(|e| GenerationError::Backend(Box::new(e)))?
                    .current_len();
                if self.eos_token_id == Some(pred) {
                    hit_eos = true;
                    break;
                }
                tokens.push(pred);
                next_token = pred;
                *generated += 1;
                rejected = true;
                break;
            }
        }
        Ok((cache_len, next_token, rejected, hit_eos))
    }

    /// Encode a multi-turn conversation, applying the chat template.
    pub fn encode_conversation(&self, messages: &[(&str, &str)]) -> GenerationResult<Vec<u32>> {
        let template = match self.chat_template {
            Some(ref tmpl) => tmpl,
            None => {
                let text: String = messages
                    .iter()
                    .map(|(role, content)| format!("{}: {}\n", role, content))
                    .collect();
                let text = format!("{}assistant: ", text);
                return self.encode_text(&text);
            }
        };

        let segments = Self::build_multi_turn_segments(messages, template);

        let mut token_ids = Vec::new();
        let mut all_resolved = true;

        for seg in &segments {
            match seg {
                TemplateSegment::Special(tok) => {
                    if let Some(id) = self.lookup_token(tok) {
                        token_ids.push(id);
                    } else {
                        all_resolved = false;
                        break;
                    }
                }
                TemplateSegment::SpecialId(id) => {
                    token_ids.push(*id);
                }
                TemplateSegment::Text(text) => {
                    if !text.is_empty() {
                        let ids = self.encode_text(text)?;
                        token_ids.extend(ids);
                    }
                }
            }
        }

        if all_resolved {
            return Ok(token_ids);
        }

        let formatted: String = segments
            .iter()
            .map(|seg| match seg {
                TemplateSegment::Special(s) => s.as_str(),
                TemplateSegment::SpecialId(_) => "",
                TemplateSegment::Text(t) => t.as_str(),
            })
            .collect();
        self.encode_text(&formatted)
    }

    fn resolve_stop_tokens(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        let candidates = ["<end_of_turn>", "<|im_end|>", "</s>", "<|eot_id|>"];
        for name in &candidates {
            if let Some(id) = self.lookup_token(name) {
                ids.push(id);
            }
        }
        ids
    }

    fn is_stop_token(&self, token: u32, end_of_turn_ids: &[u32]) -> bool {
        if let Some(eos) = self.eos_token_id {
            if token == eos {
                return true;
            }
        }
        end_of_turn_ids.contains(&token)
    }

    /// Generate a single assistant turn in a multi-turn conversation with streaming.
    pub fn generate_turn_stream<F: FnMut(u32) -> bool>(
        &self,
        messages: &[(&str, &str)],
        max_tokens: usize,
        callback: F,
    ) -> GenerationResult<String> {
        self.validate_params()?;
        let mut tokens = self.encode_conversation(messages)?;
        if let Some(bos) = self.bos_token_id {
            tokens.insert(0, bos);
        }
        let prompt_len = tokens.len();
        let session = self.create_session(1)?;

        let res = (|| {
            let mut reuse_start = 0usize;
            if let Some(ref pc) = self.prefix_cache {
                if let Some((entry_tokens, entry)) = pc
                    .take_longest_prefix(TakeLongestPrefixPrefixCacheRequest::new(&tokens))
                    .ok()
                    .and_then(|res| res.entry().lock().ok().and_then(|mut g| g.take()))
                {
                    let lcp = entry_tokens
                        .iter()
                        .zip(tokens.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    if lcp > 0 && lcp < prompt_len {
                        if let Ok(restored) = self.engine.restore_prefix(
                            RestorePrefixModelEngineRequest::new(session, llmodel_model_api::PrefixHandle::try_new(entry.handle_id()).map_err(|e| GenerationError::Generation(e))?),
                        ) {
                            let target_len = lcp.min(restored.restored_len());
                            if target_len < restored.restored_len() {
                                if let Ok(trunc) = self.engine.truncate_session(
                                    TruncateSessionModelEngineRequest::new(session, target_len),
                                ) {
                                    reuse_start = trunc.current_len();
                                }
                            } else {
                                reuse_start = restored.restored_len();
                            }
                            if reuse_start > 0 {
                                tracing::info!("[kv-reuse] prefix hit {}/{} tokens", reuse_start, prompt_len);
                            }
                        }
                    }
                }
            }

            let _t_prefill = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
            let (last_logits, _) = self.prefill(&tokens[reuse_start..], session)?;
            if let Some(t) = _t_prefill {
                tracing::debug!(
                    "[perf] generator::prefill tokens={} (reused={}) {:.3}ms",
                    tokens.len() - reuse_start,
                    reuse_start,
                    t.elapsed().as_secs_f64() * 1000.0
                );
            }

            self.decode_from_prefill(tokens, last_logits, session, prompt_len, max_tokens, callback)
        })();

        self.close_session(session);
        res
    }

    /// Generate a multimodal chat-turn completion with image/video frame byte buffers.
    pub fn generate_turn_multimodal_stream<F: FnMut(u32) -> bool>(
        &self,
        messages: &[(&str, &str)],
        images: &[Vec<u8>],
        max_tokens: usize,
        callback: F,
    ) -> GenerationResult<String> {
        if images.is_empty() {
            return self.generate_turn_stream(messages, max_tokens, callback);
        }
        self.validate_params()?;

        let mut tokens = self.encode_conversation(messages)?;
        if let Some(bos) = self.bos_token_id {
            tokens.insert(0, bos);
        }
        let prompt_len = tokens.len();
        let session = self.create_session(1)?;

        let res = (|| {
            let mm = self
                .engine
                .forward_multimodal(ForwardMultimodalModelEngineRequest::new(
                    &tokens,
                    images,
                    Some(session),
                    true,
                ))
                .map_err(|e| GenerationError::Backend(Box::new(e)))?;
            let last_logits = mm.logits().to_vec();
            self.decode_from_prefill(tokens, last_logits, session, prompt_len, max_tokens, callback)
        })();

        self.close_session(session);
        res
    }

    fn store_prefix_snapshot(&self, tokens: Vec<u32>, session: SessionHandle) {
        if let Some(ref pc) = self.prefix_cache {
            if let Ok(snap) = self
                .engine
                .snapshot_prefix(SnapshotPrefixModelEngineRequest::new(session))
            {
                let Ok(entry) = PrefixCacheEntry::try_new(snap.prefix().id(), snap.token_len()) else { return; };
                let _ = pc.store(StorePrefixCacheRequest::new(tokens, entry));
            }
        }
    }

    fn decode_from_prefill<F: FnMut(u32) -> bool>(
        &self,
        mut tokens: Vec<u32>,
        last_logits: Vec<f32>,
        session: SessionHandle,
        prompt_len: usize,
        max_tokens: usize,
        mut callback: F,
    ) -> GenerationResult<String> {
        let mut buf_logits: Vec<f32> = Vec::with_capacity(self.vocab_size);
        let mut sort_buf: Vec<(f32, usize)> = Vec::with_capacity(self.vocab_size);
        let end_of_turn_ids = self.resolve_stop_tokens();
        let mut generated_text = String::new();
        let mut masked_logits = Vec::new();

        let _t_sample = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
        let mut next_token = self.sample_with_constraint(
            &last_logits,
            &tokens,
            &mut buf_logits,
            &mut sort_buf,
            &generated_text,
            &end_of_turn_ids,
            &mut masked_logits,
        );
        if let Some(t) = _t_sample {
            tracing::debug!("[perf] generator::sample {:.3}ms", t.elapsed().as_secs_f64() * 1000.0);
        }

        if self.is_stop_token(next_token, &end_of_turn_ids) {
            self.store_prefix_snapshot(tokens, session);
            return Ok(String::new());
        }
        tokens.push(next_token);
        if self.tool_constraint.is_some() {
            if let Ok(piece) = self.decode_tokens(&[next_token]) {
                generated_text.push_str(&piece);
            }
        }
        if !callback(next_token) {
            let decoded = self.decode_tokens(&tokens[prompt_len..])?;
            self.store_prefix_snapshot(tokens, session);
            return Ok(decoded);
        }

        let mut step_logits: Vec<f32> = Vec::with_capacity(self.vocab_size);
        for _ in 1..max_tokens {
            self.check_deadline()?;
            let _t_step = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };

            let _t_model = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
            let _ = self.decode_step_into(next_token, session, &mut step_logits)?;
            let model_ms = _t_model.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            let _t_s = if tracing::enabled!(tracing::Level::DEBUG) { Some(Instant::now()) } else { None };
            next_token = self.sample_with_constraint(
                &step_logits,
                &tokens,
                &mut buf_logits,
                &mut sort_buf,
                &generated_text,
                &end_of_turn_ids,
                &mut masked_logits,
            );
            let sample_ms = _t_s.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            if let Some(t) = _t_step {
                tracing::debug!(
                    "[perf] generator::decode_step token={} model={:.3}ms sample={:.3}ms total={:.3}ms",
                    tokens.len(), model_ms, sample_ms, t.elapsed().as_secs_f64() * 1000.0
                );
            }

            if self.is_stop_token(next_token, &end_of_turn_ids) {
                break;
            }
            tokens.push(next_token);
            if self.tool_constraint.is_some() {
                if let Ok(piece) = self.decode_tokens(&[next_token]) {
                    generated_text.push_str(&piece);
                }
            }
            if !callback(next_token) {
                break;
            }
        }

        let decoded = self.decode_tokens(&tokens[prompt_len..])?;
        self.store_prefix_snapshot(tokens, session);
        Ok(decoded)
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_with_constraint(
        &self,
        logits: &[f32],
        tokens: &[u32],
        buf_logits: &mut Vec<f32>,
        sort_buf: &mut Vec<(f32, usize)>,
        generated_text: &str,
        end_of_turn_ids: &[u32],
        scratch: &mut Vec<f32>,
    ) -> u32 {
        if let Some(ref tc) = self.tool_constraint {
            if Self::should_mask_stop_tokens(generated_text, tc) {
                scratch.clear();
                scratch.extend_from_slice(logits);
                if let Some(eos) = self.eos_token_id {
                    if let Some(v) = scratch.get_mut(eos as usize) {
                        *v = f32::NEG_INFINITY;
                    }
                }
                for &id in end_of_turn_ids {
                    if let Some(v) = scratch.get_mut(id as usize) {
                        *v = f32::NEG_INFINITY;
                    }
                }
                return self.sample_token(scratch, tokens, buf_logits, sort_buf);
            }
        }
        self.sample_token(logits, tokens, buf_logits, sort_buf)
    }

    fn build_template_segments(prompt: &str, template: &str) -> Vec<TemplateSegment> {
        if template.contains("<|user|>") || template.contains("<|system|>") {
            return vec![
                TemplateSegment::Special("<|system|>".into()),
                TemplateSegment::Text("\nYou are a helpful assistant.".into()),
                TemplateSegment::Special("</s>".into()),
                TemplateSegment::Text("\n".into()),
                TemplateSegment::Special("<|user|>".into()),
                TemplateSegment::Text(format!("\n{}", prompt)),
                TemplateSegment::Special("</s>".into()),
                TemplateSegment::Text("\n".into()),
                TemplateSegment::Special("<|assistant|>".into()),
                TemplateSegment::Text("\n".into()),
            ];
        }

        if template.contains("[INST]") {
            return vec![
                TemplateSegment::Special("[INST]".into()),
                TemplateSegment::Text(format!(" {} ", prompt)),
                TemplateSegment::Special("[/INST]".into()),
            ];
        }

        if template.contains("<|im_start|>") {
            let assistant_prefix = if template.contains("<think>") && template.contains("</think>") {
                "assistant\n<think>\n\n</think>\n\n"
            } else {
                "assistant\n"
            };
            return vec![
                TemplateSegment::Special("<|im_start|>".into()),
                TemplateSegment::Text("system\nYou are a helpful assistant.".into()),
                TemplateSegment::Special("<|im_end|>".into()),
                TemplateSegment::Text("\n".into()),
                TemplateSegment::Special("<|im_start|>".into()),
                TemplateSegment::Text(format!("user\n{}", prompt)),
                TemplateSegment::Special("<|im_end|>".into()),
                TemplateSegment::Text("\n".into()),
                TemplateSegment::Special("<|im_start|>".into()),
                TemplateSegment::Text(assistant_prefix.into()),
            ];
        }

        if template.contains("<|turn>") {
            return vec![
                TemplateSegment::SpecialId(105),
                TemplateSegment::Text(format!("user\n{}", prompt)),
                TemplateSegment::SpecialId(106),
                TemplateSegment::Text("\n".into()),
                TemplateSegment::SpecialId(105),
                TemplateSegment::Text("model\n".into()),
            ];
        }

        tracing::warn!("unrecognized chat template format, falling back to plain text encoding");
        vec![TemplateSegment::Text(prompt.to_string())]
    }

    fn build_multi_turn_segments(
        messages: &[(&str, &str)],
        template: &str,
    ) -> Vec<TemplateSegment> {
        let mut segments = Vec::new();

        if template.contains("<|turn>") {
            for &(role, content) in messages {
                let model_role = if role == "assistant" { "model" } else { role };
                segments.push(TemplateSegment::SpecialId(105));
                segments.push(TemplateSegment::Text(format!("{}\n{}", model_role, content)));
                segments.push(TemplateSegment::SpecialId(106));
                segments.push(TemplateSegment::Text("\n".into()));
            }
            segments.push(TemplateSegment::SpecialId(105));
            segments.push(TemplateSegment::Text("model\n".into()));
            return segments;
        }

        if template.contains("<|user|>") || template.contains("<|system|>") {
            for &(role, content) in messages {
                let tag = match role {
                    "system" => "<|system|>",
                    "assistant" => "<|assistant|>",
                    _ => "<|user|>",
                };
                segments.push(TemplateSegment::Special(tag.into()));
                segments.push(TemplateSegment::Text(format!("\n{}", content)));
                segments.push(TemplateSegment::Special("</s>".into()));
                segments.push(TemplateSegment::Text("\n".into()));
            }
            segments.push(TemplateSegment::Special("<|assistant|>".into()));
            segments.push(TemplateSegment::Text("\n".into()));
            return segments;
        }

        if template.contains("[INST]") {
            for &(role, content) in messages {
                if role == "assistant" {
                    segments.push(TemplateSegment::Text(format!(" {} ", content)));
                    segments.push(TemplateSegment::Special("</s>".into()));
                } else {
                    segments.push(TemplateSegment::Special("[INST]".into()));
                    segments.push(TemplateSegment::Text(format!(" {} ", content)));
                    segments.push(TemplateSegment::Special("[/INST]".into()));
                }
            }
            return segments;
        }

        if template.contains("<|im_start|>") {
            let assistant_prefix = if template.contains("<think>") && template.contains("</think>") {
                "assistant\n<think>\n\n</think>\n\n"
            } else {
                "assistant\n"
            };
            for &(role, content) in messages {
                segments.push(TemplateSegment::Special("<|im_start|>".into()));
                segments.push(TemplateSegment::Text(format!("{}\n{}", role, content)));
                segments.push(TemplateSegment::Special("<|im_end|>".into()));
                segments.push(TemplateSegment::Text("\n".into()));
            }
            segments.push(TemplateSegment::Special("<|im_start|>".into()));
            segments.push(TemplateSegment::Text(assistant_prefix.into()));
            return segments;
        }

        tracing::warn!("unrecognized chat template format for multi-turn, falling back to plain text");
        let text: String = messages
            .iter()
            .map(|(role, content)| format!("{}: {}\n", role, content))
            .collect();
        segments.push(TemplateSegment::Text(text));
        segments.push(TemplateSegment::Text("assistant: ".into()));
        segments
    }

    fn should_mask_stop_tokens(generated: &str, tc: &ToolCallConstraint) -> bool {
        let opens = generated.matches("<tool_call>").count();
        let closes = generated.matches("</tool_call>").count();
        if tc.enforce_tag_closure() && opens > closes {
            return true;
        }
        if tc.require_tool_call() && closes == 0 {
            return true;
        }
        false
    }
}
