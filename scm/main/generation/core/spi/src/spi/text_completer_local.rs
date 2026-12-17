use llmmodel_layers::{KVCache, RecurrentSnapshot};

/// Cached KV + recurrent state from the previous turn for zero-copy prefix reuse.
pub(crate) struct PrefixCacheEntry {
    tokens: Vec<u32>,
    cache: KVCache,
    prompt_snapshot: Option<RecurrentSnapshot>,
}

impl PrefixCacheEntry {
    /// Create a cached prefix entry from tokens, KV cache, and optional recurrent snapshot.
    pub(crate) fn new(
        tokens: Vec<u32>,
        cache: KVCache,
        prompt_snapshot: Option<RecurrentSnapshot>,
    ) -> Self {
        Self {
            tokens,
            cache,
            prompt_snapshot,
        }
    }

    /// Consume the entry into `(tokens, cache, prompt_snapshot)`.
    pub(crate) fn into_parts(self) -> (Vec<u32>, KVCache, Option<RecurrentSnapshot>) {
        (self.tokens, self.cache, self.prompt_snapshot)
    }
}

/// Shared single-slot prefix cache owned by `DefaultModel`.
pub(crate) type SharedPrefixCache = std::sync::Arc<std::sync::Mutex<Option<PrefixCacheEntry>>>;
pub(crate) mod sampling_buffer {
// Sampling functions for language model inference.
//
// Operates on raw logit slices (not Tensor) for efficiency.

use rand::Rng;

/// Pre-allocated buffers for the sampling pipeline, reused across decode steps
/// to avoid per-token heap allocations.
pub(crate) struct SamplingBuffer {
    logits: Vec<f32>,
    sort_buf: Vec<(f32, usize)>,
}

impl SamplingBuffer {
    /// Create a new sampling buffer sized for the given vocabulary.
    pub(crate) fn new(vocab_size: usize) -> Self {
        Self {
            logits: Vec::with_capacity(vocab_size),
            sort_buf: Vec::with_capacity(vocab_size),
        }
    }

    /// Mutable access to `(logits, sort_buf)` for buffered sampling.
    pub(crate) fn parts_mut(&mut self) -> (&mut Vec<f32>, &mut Vec<(f32, usize)>) {
        (&mut self.logits, &mut self.sort_buf)
    }

    /// Return the index of the maximum value in the logit slice.
    pub(crate) fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0u32;
    let mut max_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_val {
            max_val = v;
            best = i as u32;
        }
    }
    best
}

/// Apply repetition penalty (HuggingFace convention):
/// - positive logits are divided by `penalty`
/// - negative logits are multiplied by `penalty`
pub(crate) fn apply_repetition_penalty(logits: &mut [f32], past_tokens: &[u32], penalty: f32) {
    for &tok in past_tokens {
        let idx = tok as usize;
        if idx < logits.len() {
            if logits[idx] > 0.0 {
                logits[idx] /= penalty;
            } else {
                logits[idx] *= penalty;
            }
        }
    }
}

/// Keep only the top-k logits; set the rest to NEG_INFINITY.
/// If k >= logits.len(), this is a no-op.
///
/// For small k (<=1024), uses a compact buffer instead of copying the full
/// vocab, reducing allocation from ~1 MB to ~8 KB for typical vocab sizes.
pub(crate) fn apply_top_k(logits: &mut [f32], k: usize) {
    if k >= logits.len() {
        return;
    }

    let threshold = if k <= 1024 {
        // Small k: collect top-k candidates in a compact buffer (≤2k elements)
        // instead of cloning the entire vocab-sized slice.
        let mut buf: Vec<f32> = Vec::with_capacity(2 * k);
        for &v in logits.iter() {
            buf.push(v);
            if buf.len() == 2 * k {
                let pivot = buf.len() - k;
                buf.select_nth_unstable_by(pivot, |a, b| a.total_cmp(b));
                buf.drain(..pivot);
            }
        }
        if buf.len() > k {
            let pivot = buf.len() - k;
            buf.select_nth_unstable_by(pivot, |a, b| a.total_cmp(b));
            buf[pivot]
        } else {
            *buf.iter().min_by(|a, b| a.total_cmp(b)).unwrap()
        }
    } else {
        // Large k: full copy + select_nth (original approach)
        let mut vals: Vec<f32> = logits.to_vec();
        let pivot = vals.len() - k;
        vals.select_nth_unstable_by(pivot, |a: &f32, b: &f32| a.total_cmp(b));
        vals[pivot]
    };

    for v in logits.iter_mut() {
        if *v < threshold {
            *v = f32::NEG_INFINITY;
        }
    }
}

/// Apply nucleus (top-p) sampling: keep the smallest set of tokens whose
/// cumulative probability exceeds `p`, mask the rest to NEG_INFINITY.
///
/// Uses a single `Vec<(f32, usize)>` allocation instead of 4 separate Vecs.
pub(crate) fn apply_top_p(logits: &mut [f32], p: f32) {
    if p >= 1.0 {
        return;
    }

    // Stable softmax — compute sum without allocating
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&v| (v - max_val).exp()).sum();

    // Single allocation: (probability, original_index) pairs
    let mut prob_idx: Vec<(f32, usize)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| ((v - max_val).exp() / sum, i))
        .collect();

    // Sort by probability descending
    prob_idx.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    // Find cutoff index where cumulative probability reaches p
    let mut cumsum = 0.0f32;
    let mut cutoff = prob_idx.len();
    for (i, &(prob, _)) in prob_idx.iter().enumerate() {
        cumsum += prob;
        if cumsum >= p {
            cutoff = i + 1;
            break;
        }
    }

    // Mask tokens beyond the cutoff directly
    for &(_, idx) in &prob_idx[cutoff..] {
        logits[idx] = f32::NEG_INFINITY;
    }
}

/// Like `apply_top_p` but reuses a caller-provided sort buffer to avoid
/// per-token allocation of the `(prob, index)` pairs.
pub(crate) fn apply_top_p_buffered(logits: &mut [f32], p: f32, sort_buf: &mut Vec<(f32, usize)>) {
    if p >= 1.0 {
        return;
    }

    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&v| (v - max_val).exp()).sum();

    sort_buf.clear();
    sort_buf.extend(
        logits
            .iter()
            .enumerate()
            .map(|(i, &v)| ((v - max_val).exp() / sum, i)),
    );

    sort_buf.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let mut cumsum = 0.0f32;
    let mut cutoff = sort_buf.len();
    for (i, &(prob, _)) in sort_buf.iter().enumerate() {
        cumsum += prob;
        if cumsum >= p {
            cutoff = i + 1;
            break;
        }
    }

    for &(_, idx) in &sort_buf[cutoff..] {
        logits[idx] = f32::NEG_INFINITY;
    }
}

/// Sample from a categorical distribution defined by logits (not probabilities).
/// Applies stable softmax internally then draws using the given RNG.
///
/// Zero-allocation: uses two streaming passes instead of materializing
/// `exps` and `probs` Vecs (saves ~2 MB per call for 256K vocab).
pub(crate) fn sample_categorical<R: Rng>(logits: &[f32], rng: &mut R) -> u32 {
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    // First pass: compute sum(exp(logit - max))
    let sum: f32 = logits.iter().map(|&v| (v - max_val).exp()).sum();

    // Second pass: cumulative sampling against r * sum threshold
    let threshold = rng.r#gen::<f32>() * sum;
    let mut cumsum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        cumsum += (v - max_val).exp();
        if cumsum > threshold {
            return i as u32;
        }
    }
    (logits.len() - 1) as u32
}

/// Compute log-softmax of logits: log(softmax(x))
#[cfg(test)]
pub(crate) fn compute_log_probs(logits: &[f32]) -> Vec<f32> {
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let log_sum_exp = logits
        .iter()
        .map(|&v| (v - max_val).exp())
        .sum::<f32>()
        .ln()
        + max_val;
    logits.iter().map(|&v| v - log_sum_exp).collect()
}

    /// Return indices of the top-n values in descending order.
    #[cfg(test)]
    pub(crate) fn top_n_indices(values: &[f32], n: usize) -> Vec<usize> {
        let mut indexed: Vec<(usize, f32)> = values.iter().copied().enumerate().collect();
        indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        indexed.iter().take(n).map(|&(i, _)| i).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_argmax() {
        assert_eq!(SamplingBuffer::argmax(&[1.0, 3.0, 2.0]), 1);
        assert_eq!(SamplingBuffer::argmax(&[5.0]), 0);
        assert_eq!(SamplingBuffer::argmax(&[-1.0, -2.0, -0.5]), 2);
    }

    #[test]
    fn test_top_k_basic() {
        let mut logits = vec![1.0, 5.0, 3.0, 2.0, 4.0];
        SamplingBuffer::apply_top_k(&mut logits, 2);
        let finite_count = logits.iter().filter(|v| v.is_finite()).count();
        assert!(finite_count >= 2);
        assert!(logits[1].is_finite()); // 5.0
        assert!(logits[4].is_finite()); // 4.0
    }

    #[test]
    fn test_top_k_larger_than_vocab() {
        let mut logits = vec![1.0, 2.0, 3.0];
        let original = logits.clone();
        SamplingBuffer::apply_top_k(&mut logits, 10);
        assert_eq!(logits, original);
    }

    #[test]
    fn test_top_p_keeps_minimum_set() {
        let mut logits = vec![10.0, -10.0, -10.0, -10.0];
        SamplingBuffer::apply_top_p(&mut logits, 0.9);
        assert!(logits[0].is_finite());
        for &v in &logits[1..] {
            assert_eq!(v, f32::NEG_INFINITY);
        }
    }

    #[test]
    fn test_top_p_one_keeps_all() {
        let mut logits = vec![1.0, 2.0, 3.0, 4.0];
        let original = logits.clone();
        SamplingBuffer::apply_top_p(&mut logits, 1.0);
        assert_eq!(logits, original);
    }

    #[test]
    fn test_repetition_penalty_positive_logits() {
        let mut logits = vec![2.0, 4.0, 6.0];
        SamplingBuffer::apply_repetition_penalty(&mut logits, &[0, 2], 2.0);
        assert!((logits[0] - 1.0).abs() < 1e-6);
        assert!((logits[1] - 4.0).abs() < 1e-6);
        assert!((logits[2] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_repetition_penalty_negative_logits() {
        let mut logits = vec![-2.0, 1.0, -3.0];
        SamplingBuffer::apply_repetition_penalty(&mut logits, &[0, 2], 2.0);
        assert!((logits[0] - (-4.0)).abs() < 1e-6);
        assert!((logits[1] - 1.0).abs() < 1e-6);
        assert!((logits[2] - (-6.0)).abs() < 1e-6);
    }

    #[test]
    fn test_sample_categorical_deterministic() {
        let logits = vec![f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY];
        let mut rng = rand::thread_rng();
        for _ in 0..20 {
            assert_eq!(SamplingBuffer::sample_categorical(&logits, &mut rng), 1);
        }
    }

    #[test]
    fn test_sample_categorical_distribution() {
        let logits = vec![0.0; 4];
        let mut rng = rand::thread_rng();
        let mut counts = [0u32; 4];
        let n = 4000;
        for _ in 0..n {
            let idx = SamplingBuffer::sample_categorical(&logits, &mut rng) as usize;
            counts[idx] += 1;
        }
        for &c in &counts {
            assert!(c > 500, "bucket count {} too low", c);
            assert!(c < 1500, "bucket count {} too high", c);
        }
    }

    #[test]
    fn test_log_probs() {
        let logits = vec![1.0, 2.0, 3.0];
        let lp = SamplingBuffer::compute_log_probs(&logits);
        // log_probs should sum to ~0 in exp space (i.e. exp(lp).sum() ≈ 1.0)
        let sum: f32 = lp.iter().map(|&v| v.exp()).sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_top_n_indices() {
        let vals = vec![1.0, 5.0, 3.0, 4.0, 2.0];
        let top2 = SamplingBuffer::top_n_indices(&vals, 2);
        assert_eq!(top2, vec![1, 3]); // indices of 5.0 and 4.0
    }

    // ==================== SamplingBuffer / buffered sampling tests ====================

    #[test]
    fn test_sampling_buffer_creation() {
        let mut buf = SamplingBuffer::new(32000);
        let (logits, sort_buf) = buf.parts_mut();
        assert_eq!(logits.len(), 0);
        assert!(logits.capacity() >= 32000);
        assert_eq!(sort_buf.len(), 0);
        assert!(sort_buf.capacity() >= 32000);
    }

    #[test]
    fn test_top_p_buffered_matches_original() {
        // apply_top_p_buffered should produce the same result as apply_top_p
        let original = vec![3.0, 1.0, 0.5, -1.0, 2.0, -5.0, 0.0, 1.5];
        for p in &[0.5, 0.8, 0.9, 0.95] {
            let mut logits_orig = original.clone();
            let mut logits_buf = original.clone();
            let mut sort_buf = Vec::new();

            SamplingBuffer::apply_top_p(&mut logits_orig, *p);
            SamplingBuffer::apply_top_p_buffered(&mut logits_buf, *p, &mut sort_buf);

            for (i, (a, b)) in logits_orig.iter().zip(logits_buf.iter()).enumerate() {
                assert_eq!(*a, *b,
                    "mismatch at index {} for p={}: orig={}, buffered={}", i, p, a, b);
            }
        }
    }

    #[test]
    fn test_top_p_buffered_p_one_keeps_all() {
        let mut logits = vec![1.0, 2.0, 3.0, 4.0];
        let original = logits.clone();
        let mut sort_buf = Vec::new();
        SamplingBuffer::apply_top_p_buffered(&mut logits, 1.0, &mut sort_buf);
        assert_eq!(logits, original);
    }

    #[test]
    fn test_top_p_buffered_dominant_token() {
        // One token dominates — only it should survive
        let mut logits = vec![10.0, -10.0, -10.0, -10.0];
        let mut sort_buf = Vec::new();
        SamplingBuffer::apply_top_p_buffered(&mut logits, 0.9, &mut sort_buf);
        assert!(logits[0].is_finite());
        for &v in &logits[1..] {
            assert_eq!(v, f32::NEG_INFINITY);
        }
    }

    #[test]
    fn test_top_p_buffered_reuses_buffer() {
        // Call multiple times — the sort_buf should be reused without growing
        let mut sort_buf: Vec<(f32, usize)> = Vec::with_capacity(8);

        let mut logits1 = vec![3.0, 1.0, 0.5, -1.0, 2.0, -5.0, 0.0, 1.5];
        SamplingBuffer::apply_top_p_buffered(&mut logits1, 0.9, &mut sort_buf);
        let cap_after_first = sort_buf.capacity();

        let mut logits2 = vec![0.0, 2.0, -1.0, 3.0, 1.0, -2.0, 0.5, -0.5];
        SamplingBuffer::apply_top_p_buffered(&mut logits2, 0.9, &mut sort_buf);
        // Capacity should not have grown (buffer reused)
        assert_eq!(sort_buf.capacity(), cap_after_first);
    }

    #[test]
    fn test_sampling_buffer_logits_reuse() {
        // Verify the logits buffer is reused across calls
        let mut buf = SamplingBuffer::new(4);
        let (logits, _) = buf.parts_mut();
        // First use
        logits.clear();
        logits.extend_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(logits.len(), 4);
        let cap = logits.capacity();

        // Second use with same size — no reallocation
        logits.clear();
        logits.extend_from_slice(&[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(logits.len(), 4);
        assert_eq!(logits.capacity(), cap);
        assert_eq!(logits, &vec![5.0, 6.0, 7.0, 8.0]);
    }
}

#[cfg(test)]
pub(crate) fn init_test_runtime() {
    use infer_hardware_api::{Hardware, HardwareBuilder, HardwareSvc};
    use infer_hardware_spi::SpiHardwareSvc;
    use infer_workload_engine_api::{WorkloadEngineBuilder, WorkloadEngineSvc};
    use infer_workload_engine_std::StdWorkloadEngineSvc;

    let profile = SpiHardwareSvc::builder(SpiHardwareSvc)
        .build()
        .probe_profile()
        .expect("probe test hardware profile");
    llmmodel_kernel::register_hardware_profile(profile.clone());
    swe_ml_tensor::register_hardware_profile(profile);
    let engine = <StdWorkloadEngineSvc as WorkloadEngineSvc>::builder(
        llmmodel_kernel::LlmodelWorkloadClassifier,
    )
    .build();
    llmmodel_kernel::register_workload_engine(engine);
    let tensor_engine = <StdWorkloadEngineSvc as WorkloadEngineSvc>::builder(
        llmmodel_kernel::LlmodelWorkloadClassifier,
    )
    .build();
    swe_ml_tensor::register_workload_engine(tensor_engine);
}

}





use std::time::Instant;

use microinfer_generation_api::{
    CompletionParams, GenerationError, GenerationResult, ToolCallConstraint,
};
use infer_workload_engine_api::{
    PlanWorkloadEngineRequest, WorkloadDesc, WorkloadEngine,
};
use llmmodel_model::{LanguageModel, NgramDrafter, TokenDrafter};
use self::sampling_buffer::SamplingBuffer;
use llmmodel_tokenizer::Tokenizer;
use swe_ml_tensor::{DType, Tensor, f32_vec_to_bytes};

/// A segment of a chat template: either a special token (looked up by name),
/// a special token with a known ID, or plain text (encoded normally by the tokenizer).
pub(crate) enum TemplateSegment {
    Special(String),
    /// Special token with a known ID (bypasses tokenizer lookup).
    SpecialId(u32),
    Text(String),
}



/// High-level generator combining a model, tokenizer, and sampling parameters.
///
/// Supports greedy/sampling generation, streaming output, beam search, and
/// chat template application.
pub(crate) struct Generator<'a> {
    model: &'a (dyn LanguageModel + Sync),
    tokenizer: &'a (dyn Tokenizer + Sync),
    temperature: f32,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    chat_template: Option<String>,
    deadline: Option<Instant>,
    context_len_override: Option<usize>,
    /// Use pre-allocated SamplingBuffer for top-p (default true).
    /// When false, allocates fresh Vec each token (baseline path).
    use_buffered_sampling: bool,
    /// Optional `(ngram_size, draft_k)` for greedy prompt-lookup speculative decoding.
    speculative_ngram: Option<(usize, usize)>,
    /// Optional shared KV/SSM prefix cache across requests.
    prefix_cache: Option<SharedPrefixCache>,
    /// Optional logit-level tool-call tag/closure guard.
    tool_constraint: Option<ToolCallConstraint>,
}

impl<'a> Generator<'a> {
    pub(crate) fn new(
        model: &'a (dyn LanguageModel + Sync),
        tokenizer: &'a (dyn Tokenizer + Sync),
        temperature: f32,
    ) -> Self {
        Self {
            model,
            tokenizer,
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

    #[cfg(test)]
    pub(crate) fn with_top_k(mut self, k: usize) -> Self {
        self.top_k = Some(k);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_top_p(mut self, p: f32) -> Self {
        self.top_p = Some(p);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_repetition_penalty(mut self, penalty: f32) -> Self {
        self.repetition_penalty = Some(penalty);
        self
    }

    pub(crate) fn with_eos_token(mut self, eos: u32) -> Self {
        self.eos_token_id = Some(eos);
        self
    }

    pub(crate) fn with_bos_token(mut self, bos: u32) -> Self {
        self.bos_token_id = Some(bos);
        self
    }

    pub(crate) fn with_chat_template(mut self, template: Option<String>) -> Self {
        self.chat_template = template;
        self
    }

    pub(crate) fn with_context_len(mut self, context_len: usize) -> Self {
        self.context_len_override = Some(context_len);
        self
    }

    /// Toggle buffered sampling. When true (default), reuses pre-allocated
    /// buffers for logits and top-p sorting. When false, allocates fresh
    /// each token (baseline path for A/B benchmarking).
    pub(crate) fn with_buffered_sampling(mut self, enabled: bool) -> Self {
        self.use_buffered_sampling = enabled;
        self
    }

    /// Apply an optimization profile to this generator's sampling behavior.
    pub(crate) fn with_optimization_profile(self, profile: swe_ml_tensor::OptProfile) -> Self {
        self.with_buffered_sampling(profile.use_buffered_sampling())
    }

    /// Enable greedy prompt-lookup n-gram speculative decoding.
    ///
    /// Active when `temperature == 0.0` and `repetition_penalty.is_none()`.
    /// Produces bit-for-bit identical output to standard greedy decoding.
    #[cfg(test)]
    pub(crate) fn with_speculative_ngram(mut self, ngram_size: usize, draft_k: usize) -> Self {
        self.speculative_ngram = Some((ngram_size.max(1), draft_k.max(1)));
        self
    }

    pub(crate) fn with_prefix_cache(mut self, prefix_cache: SharedPrefixCache) -> Self {
        self.prefix_cache = Some(prefix_cache);
        self
    }

    /// Encode a prompt, applying the chat template if configured.
    fn encode_prompt(&self, prompt: &str) -> GenerationResult<Vec<u32>> {
        let template = match self.chat_template {
            Some(ref tmpl) => tmpl,
            None => return self.tokenizer.encode(prompt).map_err(|e| GenerationError::Backend(Box::new(e))),
        };

        let segments = Self::build_template_segments(prompt, template);

        let mut token_ids = Vec::new();
        let mut all_resolved = true;

        for seg in &segments {
            match seg {
                TemplateSegment::Special(tok) => {
                    if let Some(id) = self.tokenizer.token_to_id(tok) {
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
                        let ids = self.tokenizer.encode(text).map_err(|e| GenerationError::Backend(Box::new(e)))?;
                        token_ids.extend(ids);
                    }
                }
            }
        }

        if all_resolved {
            return Ok(token_ids);
        }

        // Fallback: encode as a single formatted string
        let formatted: String = segments
            .iter()
            .map(|seg| match seg {
                TemplateSegment::Special(s) => s.as_str(),
                TemplateSegment::SpecialId(_) => "",
                TemplateSegment::Text(t) => t.as_str(),
            })
            .collect();
        self.tokenizer.encode(&formatted).map_err(|e| GenerationError::Backend(Box::new(e)))
    }

    /// Full sampling pipeline: rep_penalty → temperature → top_k → top_p → categorical/argmax.
    ///
    /// When `use_buffered_sampling` is true (default), reuses the pre-allocated
    /// `SamplingBuffer` to avoid per-token heap allocations.
    /// When false, allocates fresh each call (baseline path).
    fn sample_token(&self, logits: &[f32], past_tokens: &[u32], buf: &mut SamplingBuffer) -> u32 {
        if self.temperature < 1e-7 {
            return SamplingBuffer::argmax(logits);
        }

        if self.use_buffered_sampling {            let (buf_logits, sort_buf) = buf.parts_mut();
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
            // Allocating baseline path
            let mut logits_copy = logits.to_vec();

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
        }
    }

    fn make_cache(&self) -> KVCache {
        let max_seq = self.model.max_sequence_length();
        let effective = match self.context_len_override {
            Some(n) => n.min(max_seq),
            None => max_seq,
        };
        self.model.build_kv_cache(effective)
    }

    fn prefill(&self, tokens: &[u32], cache: &mut KVCache) -> GenerationResult<Vec<f32>> {
        let seq_len = tokens.len();
        let input_data: Vec<f32> = tokens.iter().map(|&t| t as f32).collect();
        let input_bytes = f32_vec_to_bytes(input_data);
        let input = Tensor::new(input_bytes, vec![1, seq_len], DType::F32);

        let logits = self.model.forward_last_logits_with_cache(&input, cache).map_err(|e| GenerationError::Backend(Box::new(e)))?;
        cache.advance(seq_len);

        let logits_data = logits.to_vec();
        let vocab_size = self.model.vocab_size();
        let start = logits_data.len().saturating_sub(vocab_size);
        Ok(logits_data[start..start + vocab_size].to_vec())
    }

    fn decode_step(&self, token: u32, cache: &mut KVCache) -> GenerationResult<Vec<f32>> {
        let input_val = token as f32;
        let input_bytes = input_val.to_ne_bytes().to_vec();
        let input = Tensor::new(input_bytes, vec![1, 1], DType::F32);

        let logits = self.model.forward_with_cache(&input, cache).map_err(|e| GenerationError::Backend(Box::new(e)))?;
        cache.advance(1);

        Ok(logits.to_vec())
    }

    /// Validate sampling parameters before generation.
    fn validate_params(&self) -> GenerationResult<()> {
        if self.temperature < 0.0 {
            return Err(GenerationError::Generation(
                format!("temperature must be >= 0.0, got {}", self.temperature),
            ));
        }
        if let Some(k) = self.top_k {
            if k == 0 {
                return Err(GenerationError::Generation(
                    "top_k must be > 0".into(),
                ));
            }
        }
        if let Some(p) = self.top_p {
            if p <= 0.0 || p > 1.0 {
                return Err(GenerationError::Generation(
                    format!("top_p must be in (0.0, 1.0], got {}", p),
                ));
            }
        }
        if let Some(rp) = self.repetition_penalty {
            if rp <= 0.0 {
                return Err(GenerationError::Generation(
                    format!("repetition_penalty must be > 0.0, got {}", rp),
                ));
            }
        }
        Ok(())
    }

    /// Check if the generation deadline has been exceeded.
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
    pub(crate) fn generate(&self, prompt: &str, max_tokens: usize) -> GenerationResult<String> {
        self.validate_params()?;
        let mut tokens = self.encode_prompt(prompt)?;
        if let Some(bos) = self.bos_token_id {
            tokens.insert(0, bos);
        }
        let mut cache = self.make_cache();
        let vocab_size = self.model.vocab_size().max(1);
        let spec = llmmodel_kernel::hardware_spec();
        let desc = WorkloadDesc::try_new(1, vocab_size, 1, 4, true)
            .map_err(GenerationError::Generation)?;
        let _validated = llmmodel_kernel::workload_engine()
            .plan(PlanWorkloadEngineRequest::new(spec, desc))
            .map_err(|e| GenerationError::Backend(Box::new(e)))?;
        let mut sampling_buf = SamplingBuffer::new(self.model.vocab_size());

        let _t_prefill = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
        let last_logits = self.prefill(&tokens, &mut cache)?;
        if let Some(t) = _t_prefill {
            log::debug!("[perf] generator::prefill tokens={} {:.3}ms", tokens.len(), t.elapsed().as_secs_f64() * 1000.0);
        }

        let _t_sample = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
        let mut next_token = self.sample_token(&last_logits, &tokens, &mut sampling_buf);
        if let Some(t) = _t_sample {
            log::debug!("[perf] generator::sample {:.3}ms", t.elapsed().as_secs_f64() * 1000.0);
        }

        if let Some(eos) = self.eos_token_id {
            if next_token == eos {
                return self.tokenizer.decode(&tokens).map_err(|e| GenerationError::Backend(Box::new(e)));
            }
        }
        tokens.push(next_token);

        if let Some((ngram_size, draft_k)) = self.speculative_ngram {
            if self.temperature < 1e-7 && self.repetition_penalty.is_none() && max_tokens > 1 {
                self.decode_speculative_greedy(
                    &mut tokens,
                    next_token,
                    max_tokens,
                    ngram_size,
                    draft_k,
                    &mut cache,
                )?;
                return self.tokenizer.decode(&tokens).map_err(|e| GenerationError::Backend(Box::new(e)));
            }
        }

        for _ in 1..max_tokens {
            self.check_deadline()?;
            let _t_step = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };

            let _t_model = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
            let logits = self.decode_step(next_token, &mut cache)?;
            let model_ms = _t_model.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            let _t_s = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
            next_token = self.sample_token(&logits, &tokens, &mut sampling_buf);
            let sample_ms = _t_s.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            if let Some(t) = _t_step {
                log::debug!("[perf] generator::decode_step token={} model={:.3}ms sample={:.3}ms total={:.3}ms",
                    tokens.len(), model_ms, sample_ms, t.elapsed().as_secs_f64() * 1000.0);
            }

            if let Some(eos) = self.eos_token_id {
                if next_token == eos {
                    break;
                }
            }
            tokens.push(next_token);
        }

        self.tokenizer.decode(&tokens).map_err(|e| GenerationError::Backend(Box::new(e)))
    }

    /// Generate with a streaming callback. The callback receives each new token ID
    /// and returns `true` to continue or `false` to stop early.
    pub(crate) fn generate_stream<F: FnMut(u32) -> bool>(
        &self,
        prompt: &str,
        max_tokens: usize,
        mut callback: F,
    ) -> GenerationResult<String> {
        self.validate_params()?;
        let mut tokens = self.encode_prompt(prompt)?;
        if let Some(bos) = self.bos_token_id {
            tokens.insert(0, bos);
        }
        let mut cache = self.make_cache();
        let vocab_size = self.model.vocab_size().max(1);
        let spec = llmmodel_kernel::hardware_spec();
        let desc = WorkloadDesc::try_new(1, vocab_size, 1, 4, true)
            .map_err(GenerationError::Generation)?;
        let _validated = llmmodel_kernel::workload_engine()
            .plan(PlanWorkloadEngineRequest::new(spec, desc))
            .map_err(|e| GenerationError::Backend(Box::new(e)))?;
        let mut sampling_buf = SamplingBuffer::new(self.model.vocab_size());

        let _t_prefill = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
        let last_logits = self.prefill(&tokens, &mut cache)?;
        if let Some(t) = _t_prefill {
            log::debug!("[perf] generator::prefill tokens={} {:.3}ms", tokens.len(), t.elapsed().as_secs_f64() * 1000.0);
        }

        let _t_sample = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
        let mut next_token = self.sample_token(&last_logits, &tokens, &mut sampling_buf);
        if let Some(t) = _t_sample {
            log::debug!("[perf] generator::sample {:.3}ms", t.elapsed().as_secs_f64() * 1000.0);
        }

        if let Some(eos) = self.eos_token_id {
            if next_token == eos {
                return self.tokenizer.decode(&tokens).map_err(|e| GenerationError::Backend(Box::new(e)));
            }
        }
        tokens.push(next_token);
        if !callback(next_token) {
            return self.tokenizer.decode(&tokens).map_err(|e| GenerationError::Backend(Box::new(e)));
        }

        for _ in 1..max_tokens {
            self.check_deadline()?;
            let _t_step = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };

            let _t_model = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
            let logits = self.decode_step(next_token, &mut cache)?;
            let model_ms = _t_model.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            let _t_s = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
            next_token = self.sample_token(&logits, &tokens, &mut sampling_buf);
            let sample_ms = _t_s.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            if let Some(t) = _t_step {
                log::debug!("[perf] generator::decode_step token={} model={:.3}ms sample={:.3}ms total={:.3}ms",
                    tokens.len(), model_ms, sample_ms, t.elapsed().as_secs_f64() * 1000.0);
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

        self.tokenizer.decode(&tokens).map_err(|e| GenerationError::Backend(Box::new(e)))
    }

    /// Beam search generation. Maintains `beam_width` candidate sequences
    /// and returns the highest-scoring completed sequence.
    #[cfg(test)]
    pub(crate) fn generate_beam(
        &self,
        prompt: &str,
        max_tokens: usize,
        beam_width: usize,
    ) -> GenerationResult<String> {
        self.validate_params()?;
        let prompt_tokens = self
            .tokenizer
            .encode(prompt)
            .map_err(|e| GenerationError::Backend(Box::new(e)))?;
        let mut cache = self.make_cache();

        let logits = self.prefill(&prompt_tokens, &mut cache)?;
        let log_probs = SamplingBuffer::compute_log_probs(&logits);

        let top_tokens = SamplingBuffer::top_n_indices(&log_probs, beam_width);
        let mut beams: Vec<BeamHypothesis> = Vec::with_capacity(beam_width);

        for &tok_idx in &top_tokens {
            let mut tokens = prompt_tokens.clone();
            tokens.push(tok_idx as u32);

            let beam_cache = cache
                .deep_clone()
                .map_err(|e| GenerationError::Backend(Box::new(e)))?;
            let finished = self
                .eos_token_id
                .is_some_and(|eos| tok_idx as u32 == eos);

            beams.push(BeamHypothesis {
                tokens,
                log_prob: log_probs[tok_idx],
                cache: beam_cache,
                finished,
            });
        }

        for _ in 1..max_tokens {
            self.check_deadline()?;
            if beams.iter().all(|b| b.finished) {
                break;
            }

            let mut candidates: Vec<BeamHypothesis> = Vec::new();

            for beam in beams.into_iter() {
                if beam.finished {
                    candidates.push(beam);
                    continue;
                }

                let last_token = *beam.tokens.last().ok_or_else(|| {
                    GenerationError::Generation(
                        "beam search: empty token sequence".into(),
                    )
                })?;
                let mut beam_cache = beam.cache;
                let logits = self.decode_step(last_token, &mut beam_cache)?;
                let lp = SamplingBuffer::compute_log_probs(&logits);

                let top = SamplingBuffer::top_n_indices(&lp, beam_width);
                for &tok_idx in &top {
                    let mut new_tokens = beam.tokens.clone();
                    new_tokens.push(tok_idx as u32);

                    let new_cache = beam_cache
                        .deep_clone()
                        .map_err(|e| GenerationError::Backend(Box::new(e)))?;
                    let finished = self
                        .eos_token_id
                        .is_some_and(|eos| tok_idx as u32 == eos);

                    candidates.push(BeamHypothesis {
                        tokens: new_tokens,
                        log_prob: beam.log_prob + lp[tok_idx],
                        cache: new_cache,
                        finished,
                    });
                }
            }

            candidates.sort_unstable_by(|a, b| b.log_prob.total_cmp(&a.log_prob));
            candidates.truncate(beam_width);
            beams = candidates;
        }

        beams.sort_unstable_by(|a, b| b.log_prob.total_cmp(&a.log_prob));
        let best = beams.first().ok_or_else(|| {
            GenerationError::Generation(
                "beam search: no candidate beams produced".into(),
            )
        })?;
        self.tokenizer
            .decode(&best.tokens)
            .map_err(|e| GenerationError::Backend(Box::new(e)))
    }

    /// Generate completions for multiple prompts sequentially.
    #[cfg(test)]
    pub(crate) fn generate_batch(
        &self,
        prompts: &[&str],
        max_tokens: usize,
    ) -> GenerationResult<Vec<String>> {
        prompts
            .iter()
            .map(|prompt| self.generate(prompt, max_tokens))
            .collect()
    }

    /// Greedy prompt-lookup n-gram speculative decode loop.
    ///
    /// Invariant at each iteration: `tokens` ends with `next_token`, and
    /// `cache.current_len == tokens.len() - 1` (`next_token` is not yet in `cache`).
    fn decode_speculative_greedy(
        &self,
        tokens: &mut Vec<u32>,
        mut next_token: u32,
        max_tokens: usize,
        ngram_size: usize,
        draft_k: usize,
        cache: &mut KVCache,
    ) -> GenerationResult<()> {
        let mut drafter = NgramDrafter::new(ngram_size);
        let vocab_size = self.model.vocab_size();
        let max_seq = self
            .context_len_override
            .map(|n| n.min(self.model.max_sequence_length()))
            .unwrap_or_else(|| self.model.max_sequence_length());
        let mut generated = 1usize;

        while generated < max_tokens {
            self.check_deadline()?;
            let remaining = max_tokens - generated;
            let room = max_seq.saturating_sub(cache.current_len + 1);
            let k_cap = draft_k.min(remaining.saturating_sub(1)).min(room);
            let draft = if k_cap > 0 {
                drafter.draft(tokens, k_cap).map_err(|e| GenerationError::Backend(Box::new(e)))?
            } else {
                Vec::new()
            };

            if draft.is_empty() {
                let logits = self.decode_step(next_token, cache)?;
                next_token = SamplingBuffer::argmax(&logits);
                if self.eos_token_id == Some(next_token) {
                    break;
                }
                tokens.push(next_token);
                generated += 1;
                continue;
            }

            let m = draft.len();
            let base_cache_len = cache.current_len;
            let mut batch_ids = Vec::with_capacity(1 + m);
            batch_ids.push(next_token as f32);
            for &d in &draft {
                batch_ids.push(d as f32);
            }
            let input = Tensor::new(f32_vec_to_bytes(batch_ids), vec![1, 1 + m], DType::F32);
            let logits = self.model.forward_with_cache(&input, cache).map_err(|e| GenerationError::Backend(Box::new(e)))?;
            cache.advance(1 + m);
            let logits_data = logits.to_vec();

            let mut rejected = false;
            let mut hit_eos = false;
            for i in 0..m {
                let slice = &logits_data[i * vocab_size..(i + 1) * vocab_size];
                let pred = SamplingBuffer::argmax(slice);
                if pred == draft[i] {
                    if self.eos_token_id == Some(pred) {
                        cache.truncate(base_cache_len + 1 + i);
                        hit_eos = true;
                        break;
                    }
                    tokens.push(pred);
                    generated += 1;
                    if generated >= max_tokens {
                        cache.truncate(base_cache_len + 1 + i);
                        hit_eos = true;
                        break;
                    }
                } else {
                    cache.truncate(base_cache_len + 1 + i);
                    if self.eos_token_id == Some(pred) {
                        hit_eos = true;
                        break;
                    }
                    tokens.push(pred);
                    next_token = pred;
                    generated += 1;
                    rejected = true;
                    break;
                }
            }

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

    /// Generate greedy completions for multiple prompts using continuous batched
    /// decoding (`KVCache::new_batched` + `[B, 1]` decode steps).
    ///
    /// Prompts are grouped by encoded token length so equal-length requests share
    /// weight reads in a single batched forward pass while preserving output order.
    /// Non-greedy calls (`temperature >= 1e-7`) fall back to `generate_batch`.
    #[cfg(test)]
    pub(crate) fn generate_batch_continuous(
        &self,
        prompts: &[&str],
        max_tokens: usize,
    ) -> GenerationResult<Vec<String>> {
        self.validate_params()?;
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        if self.temperature >= 1e-7 || prompts.len() == 1 {
            return self.generate_batch(prompts, max_tokens);
        }

        // Encode all prompts and group original indices by encoded prompt length.
        let mut encoded: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
        let mut by_len: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (idx, prompt) in prompts.iter().enumerate() {
            let mut toks = self.encode_prompt(prompt)?;
            if let Some(bos) = self.bos_token_id {
                toks.insert(0, bos);
            }
            by_len.entry(toks.len()).or_default().push(idx);
            encoded.push(toks);
        }

        let max_seq = self
            .context_len_override
            .map(|n| n.min(self.model.max_sequence_length()))
            .unwrap_or_else(|| self.model.max_sequence_length());
        let vocab_size = self.model.vocab_size();
        let mut results: Vec<Option<String>> = vec![None; prompts.len()];

        for (prompt_len, indices) in by_len {
            if indices.len() == 1 || prompt_len == 0 {
                for idx in indices {
                    results[idx] = Some(self.generate(prompts[idx], max_tokens)?);
                }
                continue;
            }

            let b = indices.len();
            let mut cache = KVCache::new_batched(
                self.model.num_layers(),
                max_seq,
                self.model.head_dim(),
                self.model.num_kv_heads(),
                b,
            );

            // Batched prefill: [B, prompt_len]
            let mut prefill_data = Vec::with_capacity(b * prompt_len);
            for &idx in &indices {
                for &t in &encoded[idx] {
                    prefill_data.push(t as f32);
                }
            }
            let prefill_t = Tensor::new(
                f32_vec_to_bytes(prefill_data),
                vec![b, prompt_len],
                DType::F32,
            );
            let logits = self
                .model
                .forward_with_cache(&prefill_t, &mut cache)
                .map_err(|e| GenerationError::Backend(Box::new(e)))?;
            cache.advance(prompt_len);
            let logits_data = logits.to_vec();

            let mut seqs: Vec<Vec<u32>> = indices.iter().map(|&i| encoded[i].clone()).collect();
            let mut finished = vec![max_tokens == 0; b];
            let mut last_tokens = vec![0u32; b];

            for slot in 0..b {
                if !finished[slot] {
                    let start = (slot * prompt_len + (prompt_len - 1)) * vocab_size;
                    let tok = SamplingBuffer::argmax(&logits_data[start..start + vocab_size]);
                    if self.eos_token_id == Some(tok) {
                        finished[slot] = true;
                    } else {
                        seqs[slot].push(tok);
                        last_tokens[slot] = tok;
                    }
                }
            }

            for _ in 1..max_tokens {
                self.check_deadline()?;
                if finished.iter().all(|&f| f) || cache.current_len >= max_seq {
                    break;
                }
                let step_data: Vec<f32> = last_tokens.iter().map(|&t| t as f32).collect();
                let step_t = Tensor::new(f32_vec_to_bytes(step_data), vec![b, 1], DType::F32);
                let step_logits = self
                    .model
                    .forward_with_cache(&step_t, &mut cache)
                    .map_err(|e| GenerationError::Backend(Box::new(e)))?;
                cache.advance(1);
                let step_vec = step_logits.to_vec();

                for slot in 0..b {
                    if !finished[slot] {
                        let start = slot * vocab_size;
                        let tok = SamplingBuffer::argmax(&step_vec[start..start + vocab_size]);
                        if self.eos_token_id == Some(tok) {
                            finished[slot] = true;
                        } else {
                            seqs[slot].push(tok);
                            last_tokens[slot] = tok;
                        }
                    }
                }
            }

            for (slot, &idx) in indices.iter().enumerate() {
                results[idx] = Some(
                    self.tokenizer
                        .decode(&seqs[slot])
                        .map_err(|e| GenerationError::Backend(Box::new(e)))?,
                );
            }
        }

        Ok(results.into_iter().map(|r| r.unwrap_or_default()).collect())
    }

    /// Encode a multi-turn conversation, applying the chat template.
    /// Messages are `(role, content)` pairs where role is `"user"` or `"assistant"`.
    pub(crate) fn encode_conversation(&self, messages: &[(&str, &str)]) -> GenerationResult<Vec<u32>> {
        let template = match self.chat_template {
            Some(ref tmpl) => tmpl,
            None => {
                // No chat template — format as plain text
                let text: String = messages
                    .iter()
                    .map(|(role, content)| format!("{}: {}\n", role, content))
                    .collect();
                let text = format!("{}assistant: ", text);
                return self.tokenizer.encode(&text).map_err(|e| GenerationError::Backend(Box::new(e)));
            }
        };

        let segments = Self::build_multi_turn_segments(messages, template);

        let mut token_ids = Vec::new();
        let mut all_resolved = true;

        for seg in &segments {
            match seg {
                TemplateSegment::Special(tok) => {
                    if let Some(id) = self.tokenizer.token_to_id(tok) {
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
                        let ids = self.tokenizer.encode(text).map_err(|e| GenerationError::Backend(Box::new(e)))?;
                        token_ids.extend(ids);
                    }
                }
            }
        }

        if all_resolved {
            return Ok(token_ids);
        }

        // Fallback: encode as a single formatted string
        let formatted: String = segments
            .iter()
            .map(|seg| match seg {
                TemplateSegment::Special(s) => s.as_str(),
                TemplateSegment::SpecialId(_) => "",
                TemplateSegment::Text(t) => t.as_str(),
            })
            .collect();
        self.tokenizer.encode(&formatted).map_err(|e| GenerationError::Backend(Box::new(e)))
    }

    /// Resolve template-specific end-of-turn token IDs.
    fn resolve_stop_tokens(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        let candidates = ["<end_of_turn>", "<|im_end|>", "</s>", "<|eot_id|>"];
        for name in &candidates {
            if let Some(id) = self.tokenizer.token_to_id(name) {
                ids.push(id);
            }
        }
        ids
    }

    /// Check if a token is a stop token (EOS or end-of-turn).
    fn is_stop_token(&self, token: u32, end_of_turn_ids: &[u32]) -> bool {
        if let Some(eos) = self.eos_token_id {
            if token == eos {
                return true;
            }
        }
        end_of_turn_ids.contains(&token)
    }

    /// Generate a single assistant turn in a multi-turn conversation with streaming.
    ///
    /// Encodes the full conversation history, runs prefill + decode with the
    /// streaming callback, and returns only the assistant's new response text.
    /// Stops on EOS or template-specific end-of-turn tokens.
    pub(crate) fn generate_turn_stream<F: FnMut(u32) -> bool>(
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
        let mut reuse_start = 0usize;
        let mut cache = if let Some(ref pc) = self.prefix_cache {
            if let Some(entry) = pc.lock().ok().and_then(|mut g| g.take()) {
                let (entry_tokens, mut c, entry_snap) = entry.into_parts();
                let lcp = entry_tokens.iter()
                    .zip(tokens.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                if !c.has_recurrent_state() && lcp > 0 && lcp < prompt_len {
                    c.truncate(lcp);
                    reuse_start = lcp;
                    log::info!("[kv-reuse] attention prefix hit {}/{} tokens", lcp, prompt_len);
                } else if c.has_recurrent_state() && lcp == entry_tokens.len() && lcp < prompt_len {
                    reuse_start = lcp;
                    log::info!("[kv-reuse] hybrid KV+SSM full hit {}/{} tokens", lcp, prompt_len);
                } else if let Some(snap) = entry_snap {
                    if lcp >= snap.seq_len && snap.seq_len > 0 && snap.seq_len < prompt_len {
                        c.restore_recurrent(snap);
                        reuse_start = c.current_len;
                        log::info!("[kv-reuse] hybrid KV+SSM prompt-checkpoint hit {}/{} tokens", reuse_start, prompt_len);
                    } else {
                        log::info!(
                            "[kv-reuse] miss lcp={}/{} (prompt={}, snap={}, recurrent={})",
                            lcp,
                            entry_tokens.len(),
                            prompt_len,
                            snap.seq_len,
                            c.has_recurrent_state()
                        );
                        c.reset();
                    }
                } else {
                    log::info!(
                        "[kv-reuse] miss lcp={}/{} (prompt={}, recurrent={})",
                        lcp,
                        entry_tokens.len(),
                        prompt_len,
                        c.has_recurrent_state()
                    );
                    c.reset();
                }
                c
            } else {
                self.make_cache()
            }
        } else {
            self.make_cache()
        };

        let _t_prefill = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
        let last_logits = self.prefill(&tokens[reuse_start..], &mut cache)?;
        if let Some(t) = _t_prefill {
            log::debug!("[perf] generator::prefill tokens={} (reused={}) {:.3}ms", tokens.len() - reuse_start, reuse_start, t.elapsed().as_secs_f64() * 1000.0);
        }
        let prompt_snapshot = if self.prefix_cache.is_some() && cache.has_recurrent_state() {
            Some(cache.snapshot_recurrent())
        } else {
            None
        };

        self.decode_from_prefill(tokens, last_logits, cache, prompt_snapshot, prompt_len, max_tokens, callback)
    }

    /// Generate a multimodal chat-turn completion with image/video frame byte buffers.
    pub(crate) fn generate_turn_multimodal_stream<F: FnMut(u32) -> bool>(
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
        let vision = self.model.vision_tower().ok_or_else(|| {
            GenerationError::Generation(
                "native_rust multimodal request received, but loaded model has no vision_tower"
                    .into(),
            )
        })?;

        let mut image_embeds = Vec::with_capacity(images.len());
        for (i, bytes) in images.iter().enumerate() {
            let emb = vision
                .encode_frames(std::slice::from_ref(bytes))
                .map_err(|e| GenerationError::Generation(format!("vision encode[{}]: {}", i, e)))?;
            image_embeds.push(emb);
        }

        let mut tokens = self.encode_conversation(messages)?;
        if let Some(bos) = self.bos_token_id {
            tokens.insert(0, bos);
        }
        let embeddings = self
            .model
            .splice_multimodal_embeddings(&tokens, &image_embeds, &[])
            .map_err(|e| GenerationError::Backend(Box::new(e)))?;
        let total_seq = embeddings.shape()[1];

        let mut cache = self.make_cache();
        let logits = self
            .model
            .forward_embeddings_with_cache(&embeddings, &mut cache)
            .map_err(|e| GenerationError::Backend(Box::new(e)))?;
        cache.advance(total_seq);

        let logits_data = logits.to_vec();
        let vocab_size = self.model.vocab_size();
        let start = (total_seq - 1) * vocab_size;
        let last_logits = logits_data[start..start + vocab_size].to_vec();

        let prompt_len = tokens.len();
        self.decode_from_prefill(tokens, last_logits, cache, None, prompt_len, max_tokens, callback)
    }

    fn decode_from_prefill<F: FnMut(u32) -> bool>(
        &self,
        mut tokens: Vec<u32>,
        last_logits: Vec<f32>,
        mut cache: KVCache,
        prompt_snapshot: Option<RecurrentSnapshot>,
        prompt_len: usize,
        max_tokens: usize,
        mut callback: F,
    ) -> GenerationResult<String> {
        let mut sampling_buf = SamplingBuffer::new(self.model.vocab_size());
        let end_of_turn_ids = self.resolve_stop_tokens();
        let mut generated_text = String::new();
        let mut masked_logits = Vec::new();

        let _t_sample = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
        let mut next_token = self.sample_with_constraint(
            &last_logits,
            &tokens,
            &mut sampling_buf,
            &generated_text,
            &end_of_turn_ids,
            &mut masked_logits,
        );
        if let Some(t) = _t_sample {
            log::debug!("[perf] generator::sample {:.3}ms", t.elapsed().as_secs_f64() * 1000.0);
        }

        if self.is_stop_token(next_token, &end_of_turn_ids) {
            if let Some(ref pc) = self.prefix_cache {
                if let Ok(mut g) = pc.lock() {
                    *g = Some(PrefixCacheEntry::new(tokens, cache, prompt_snapshot));
                }
            }
            return Ok(String::new());
        }
        tokens.push(next_token);
        if self.tool_constraint.is_some() {
            if let Ok(piece) = self.tokenizer.decode(&[next_token]) {
                generated_text.push_str(&piece);
            }
        }
        if !callback(next_token) {
            let decoded = self
            .tokenizer
            .decode(&tokens[prompt_len..])
            .map_err(|e| GenerationError::Backend(Box::new(e)))?;
            if let Some(ref pc) = self.prefix_cache {
                if let Ok(mut g) = pc.lock() {
                    *g = Some(PrefixCacheEntry::new(tokens, cache, prompt_snapshot));
                }
            }
            return Ok(decoded);
        }

        for _ in 1..max_tokens {
            self.check_deadline()?;
            let _t_step = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };

            let _t_model = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
            let logits = self.decode_step(next_token, &mut cache)?;
            let model_ms = _t_model.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            let _t_s = if log::log_enabled!(log::Level::Debug) { Some(Instant::now()) } else { None };
            next_token = self.sample_with_constraint(
                &logits,
                &tokens,
                &mut sampling_buf,
                &generated_text,
                &end_of_turn_ids,
                &mut masked_logits,
            );
            let sample_ms = _t_s.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

            if let Some(t) = _t_step {
                log::debug!("[perf] generator::decode_step token={} model={:.3}ms sample={:.3}ms total={:.3}ms",
                    tokens.len(), model_ms, sample_ms, t.elapsed().as_secs_f64() * 1000.0);
            }

            if self.is_stop_token(next_token, &end_of_turn_ids) {
                break;
            }
            tokens.push(next_token);
            if self.tool_constraint.is_some() {
                if let Ok(piece) = self.tokenizer.decode(&[next_token]) {
                    generated_text.push_str(&piece);
                }
            }
            if !callback(next_token) {
                break;
            }
        }

        let decoded = self
            .tokenizer
            .decode(&tokens[prompt_len..])
            .map_err(|e| GenerationError::Backend(Box::new(e)))?;
        if let Some(ref pc) = self.prefix_cache {
            if let Ok(mut g) = pc.lock() {
                    *g = Some(PrefixCacheEntry::new(tokens, cache, prompt_snapshot));
                }
        }
        Ok(decoded)
    }
}

#[cfg(test)]
pub(crate) struct BeamHypothesis {
    tokens: Vec<u32>,
    log_prob: f32,
    cache: KVCache,
    finished: bool,
}

// ==================== TextCompleter impl ====================
//
// Adapter that lets `Generator` serve as a backend-agnostic `TextCompleter`.
// Per-request parameters (temperature, top-k, top-p, repetition penalty,
// deadline) are copied from `CompletionParams` into the Generator's fields
// at the start of each call, then the existing generate_* methods run.
//
// Callers that prefer direct Generator access (CLI, llmforge examples) can
// keep using the builder-style API; callers speaking to a `dyn Model`
// (daemon router) go through this trait instead.


impl<'a> Generator<'a> {
    /// Apply per-request sampling parameters to this Generator's fields.
    ///
    /// Called at the start of each `TextCompleter` method. Model-level
    /// defaults (EOS, BOS, chat template, context length, profile) set
    /// via `Generator::new` and the `with_*` model-default methods are
    /// left untouched.
    fn sample_with_constraint(
        &self,
        logits: &[f32],
        tokens: &[u32],
        sampling_buf: &mut SamplingBuffer,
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
                return self.sample_token(scratch, tokens, sampling_buf);
            }
        }
        self.sample_token(logits, tokens, sampling_buf)
    }

    pub(crate) fn apply_params(&mut self, params: &CompletionParams) {
        self.temperature = params.temperature();
        self.top_k = params.top_k();
        self.top_p = params.top_p();
        self.repetition_penalty = params.repetition_penalty();
        self.deadline = params.deadline();
        self.speculative_ngram = params.spec_ngram().map(|n| (n.max(1), 4));
        self.tool_constraint = params.tool_constraint().cloned();
    }



    /// Build template segments for a prompt given a chat template string.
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
                TemplateSegment::Text("assistant\n".into()),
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

        eprintln!("[warn] unrecognized chat template format, falling back to plain text encoding");
        vec![TemplateSegment::Text(prompt.to_string())]
    }

    /// Build template segments for a multi-turn conversation given a chat template string.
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
            for &(role, content) in messages {
                segments.push(TemplateSegment::Special("<|im_start|>".into()));
                segments.push(TemplateSegment::Text(format!("{}\n{}", role, content)));
                segments.push(TemplateSegment::Special("<|im_end|>".into()));
                segments.push(TemplateSegment::Text("\n".into()));
            }
            segments.push(TemplateSegment::Special("<|im_start|>".into()));
            segments.push(TemplateSegment::Text("assistant\n".into()));
            return segments;
        }

        eprintln!(
            "[warn] unrecognized chat template format for multi-turn, falling back to plain text"
        );
        let text: String = messages
            .iter()
            .map(|(role, content)| format!("{}: {}\n", role, content))
            .collect();
        segments.push(TemplateSegment::Text(text));
        segments.push(TemplateSegment::Text("assistant: ".into()));
        segments
    }

    fn should_mask_stop_tokens(
        generated: &str,
        tc: &ToolCallConstraint,
    ) -> bool {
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

#[cfg(test)]
mod tests {
    use super::*;
    use llmmodel_model::ModelConfig;
    use llmmodel_model::LlmModel;
    use llmmodel_layers::PositionEncoding;

    /// A trivial tokenizer for testing: maps bytes to token IDs.
    pub(crate) struct ByteTokenizer;

    impl Tokenizer for ByteTokenizer {
        fn encode(&self, text: &str) -> llmmodel_tokenizer::TokenizerResult<Vec<u32>> {
            Ok(text.bytes().map(|b| b as u32).collect())
        }
        fn decode(&self, tokens: &[u32]) -> llmmodel_tokenizer::TokenizerResult<String> {
            let bytes: Vec<u8> = tokens.iter().map(|&t| t as u8).collect();
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        }
        fn vocab_size(&self) -> usize {
            256
        }
        fn token_to_id(&self, _token: &str) -> Option<u32> {
            None
        }
    }

    fn tiny_model() -> LlmModel {
        let config = ModelConfig {
            architecture: "gpt2".to_string(),
            dim: 64,
            hidden_dim: 256,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: None,
            vocab_size: 256,
            norm_eps: 1e-5,
            max_seq_len: 64,
            use_bias: Some(false),
            position_encoding: PositionEncoding::Learned,
            causal: true,
            rope_theta: 10000.0,
            bos_token_id: None,
            eos_token_id: None,
            chat_template: None,
            sliding_window: None,
            attn_logit_cap: None,
            final_logit_softcapping: None,
            embedding_scale: None,
            rms_norm_offset: None,
            attention_bias: None,
            parallel_residual: None,
            num_local_experts: None,
            num_experts_per_tok: None,
            expert_shared_feed_forward_length: None,
            expert_weights_scale: None,
            head_count_kv_per_layer: None,
            head_dim: None,
            sliding_window_pattern: None,
            query_pre_attn_scalar: None,
            rope_local_base_freq: None,
            rope_scaling_factor: None,
            pooling_strategy: None,
            layer_types: None,
            global_head_dim: None,
            num_kv_shared_layers: None,
            hidden_size_per_layer_input: None,
            vocab_size_per_layer_input: None,
            use_double_wide_mlp: None,
            rope_parameters: None,
            rope_dimension_count: None,
            ssm_conv_kernel: None,
            ssm_inner_size: None,
            ssm_state_size: None,
            ssm_time_step_rank: None,
            ssm_group_count: None,
            full_attention_interval: None,
            recurrent_layers: None,
            vision_config: None,
            image_token_id: None,
            video_token_id: None,
        };
        LlmModel::new(&config).unwrap()
    }

    #[test]
    fn test_generator_basic() {
        let model = tiny_model();
        let tokenizer = ByteTokenizer;
        let generator = Generator::new(&model, &tokenizer, 0.0); // greedy
        let result = generator.generate("AB", 4).unwrap();
        // Should produce something — at least the 2-char prompt
        assert!(result.len() >= 2);
    }

    #[test]
    fn test_generator_stream() {
        let model = tiny_model();
        let tokenizer = ByteTokenizer;
        let generator = Generator::new(&model, &tokenizer, 0.7);
        let mut count = 0u32;
        let _result = generator
            .generate_stream("AB", 4, |_tok| {
                count += 1;
                true
            })
            .unwrap();
        assert!(count >= 1);
    }

    #[test]
    fn test_generator_beam() {
        let model = tiny_model();
        let tokenizer = ByteTokenizer;
        let generator = Generator::new(&model, &tokenizer, 0.0);
        let result = generator.generate_beam("AB", 4, 2).unwrap();
        assert!(result.len() >= 2);
    }

    #[test]
    fn test_generator_batch() {
        let model = tiny_model();
        let tokenizer = ByteTokenizer;
        let generator = Generator::new(&model, &tokenizer, 0.0);
        let results = generator.generate_batch(&["A", "B"], 2).unwrap();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_generator_with_sampling_params() {
        let model = tiny_model();
        let tokenizer = ByteTokenizer;
        let generator = Generator::new(&model, &tokenizer, 0.8)
            .with_top_k(10)
            .with_top_p(0.9)
            .with_repetition_penalty(1.1);
        let result = generator.generate("AB", 4).unwrap();
        assert!(result.len() >= 2);
    }

    // ==================== Configurable buffered sampling tests ====================

    #[test]
    fn test_generator_buffered_vs_unbuffered_greedy() {
        // Greedy (temperature=0) should produce identical output regardless of
        // use_buffered_sampling — argmax doesn't go through the buffer path.
        let model = tiny_model();
        let tokenizer = ByteTokenizer;

        let gen_buf = Generator::new(&model, &tokenizer, 0.0)
            .with_buffered_sampling(true);
        let gen_alloc = Generator::new(&model, &tokenizer, 0.0)
            .with_buffered_sampling(false);

        let out1 = gen_buf.generate("AB", 8).unwrap();
        let out2 = gen_alloc.generate("AB", 8).unwrap();
        assert_eq!(out1, out2, "greedy output differs between buffered and unbuffered");
    }

    #[test]
    fn test_generator_unbuffered_basic() {
        // Ensure the unbuffered path doesn't crash
        let model = tiny_model();
        let tokenizer = ByteTokenizer;
        let generator = Generator::new(&model, &tokenizer, 0.7)
            .with_buffered_sampling(false)
            .with_top_p(0.9);
        let result = generator.generate("AB", 4).unwrap();
        assert!(result.len() >= 2);
    }

    #[test]
    fn test_generator_with_optimization_profile() {
        use swe_ml_tensor::OptProfile;
        let model = tiny_model();
        let tokenizer = ByteTokenizer;

        // Baseline profile disables buffered sampling
        let generator_base = Generator::new(&model, &tokenizer, 0.0)
            .with_optimization_profile(OptProfile::Baseline);
        let out = generator_base.generate("AB", 4).unwrap();
        assert!(out.len() >= 2);

        // Optimized profile enables buffered sampling
        let generator_opt = Generator::new(&model, &tokenizer, 0.0)
            .with_optimization_profile(OptProfile::Optimized);
        let out2 = generator_opt.generate("AB", 4).unwrap();
        assert_eq!(out, out2, "optimized vs baseline greedy output should match");
    }

    #[test]
    fn test_generator_speculative_ngram_matches_greedy() {
        let model = tiny_model();
        let tokenizer = ByteTokenizer;

        let gen_std = Generator::new(&model, &tokenizer, 0.0);
        let gen_spec = Generator::new(&model, &tokenizer, 0.0)
            .with_speculative_ngram(2, 4);

        // Prompt with repeated substrings to exercise n-gram proposals and KV rollback.
        let prompt = "ABABABAB";
        let out_std = gen_std.generate(prompt, 12).unwrap();
        let out_spec = gen_spec.generate(prompt, 12).unwrap();
        assert_eq!(
            out_std, out_spec,
            "speculative n-gram greedy output must match standard greedy output bit-for-bit"
        );
    }

    #[test]
    fn test_generator_batch_continuous_matches_sequential() {
        let model = tiny_model();
        let tokenizer = ByteTokenizer;
        let generator = Generator::new(&model, &tokenizer, 0.0);

        let prompts = ["AB", "CD", "EF", "GH"];
        let seq = generator.generate_batch(&prompts, 8).unwrap();
        let batched = generator.generate_batch_continuous(&prompts, 8).unwrap();
        assert_eq!(
            seq, batched,
            "continuous batched greedy output must match sequential greedy output"
        );
    }

    #[test]
    fn test_generator_batch_continuous_heterogeneous_lengths() {
        let model = tiny_model();
        let tokenizer = ByteTokenizer;
        let generator = Generator::new(&model, &tokenizer, 0.0);

        let prompts = ["A", "BCD", "EF", "GHI", "Z"];
        let seq = generator.generate_batch(&prompts, 6).unwrap();
        let batched = generator.generate_batch_continuous(&prompts, 6).unwrap();
        assert_eq!(
            seq, batched,
            "heterogeneous-length continuous batch must preserve order and greedy equivalence"
        );
    }

    #[test]
    fn test_tool_call_constraint_masks_stop_tokens() {
        let closure_only = ToolCallConstraint::try_new(true, false).unwrap();
        assert!(!Generator::should_mask_stop_tokens("Hello!", &closure_only));
        assert!(Generator::should_mask_stop_tokens("<tool_call>{\"name\":\"pwd\"}", &closure_only));
        assert!(!Generator::should_mask_stop_tokens(
            "<tool_call>{\"name\":\"pwd\"}</tool_call>",
            &closure_only
        ));

        let required = ToolCallConstraint::try_new(true, true).unwrap();
        assert!(Generator::should_mask_stop_tokens("I will run pwd.", &required));
        assert!(Generator::should_mask_stop_tokens("<tool_call>{\"name\":\"pwd\"}", &required));
        assert!(!Generator::should_mask_stop_tokens(
            "I will run pwd.<tool_call>{\"name\":\"pwd\"}</tool_call>",
            &required
        ));
    }
}

