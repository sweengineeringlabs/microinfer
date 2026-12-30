use std::cell::RefCell;

use rand::Rng;

thread_local! {
    static TOP_K_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Stateless sampling pipeline helpers (argmax, top-k, top-p, repetition penalty, categorical).
pub struct SamplingBuffer;

impl SamplingBuffer {

    /// Return the index of the maximum value in the logit slice.
    pub fn argmax(logits: &[f32]) -> u32 {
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

    /// Apply repetition penalty (HuggingFace convention).
    pub fn apply_repetition_penalty(logits: &mut [f32], past_tokens: &[u32], penalty: f32) {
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
    pub fn apply_top_k(logits: &mut [f32], k: usize) {
        if k >= logits.len() {
            return;
        }

        let threshold = TOP_K_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.clear();
            if k <= 1024 {
                let cap = buf.capacity();
                if cap < 2 * k {
                    buf.reserve(2 * k - cap);
                }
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
                    buf.iter()
                        .copied()
                        .min_by(|a, b| a.total_cmp(b))
                        .unwrap_or(f32::NEG_INFINITY)
                }
            } else {
                buf.extend_from_slice(logits);
                let pivot = buf.len() - k;
                buf.select_nth_unstable_by(pivot, |a: &f32, b: &f32| a.total_cmp(b));
                buf[pivot]
            }
        });

        for v in logits.iter_mut() {
            if *v < threshold {
                *v = f32::NEG_INFINITY;
            }
        }
    }

    /// Apply nucleus (top-p) sampling.
    pub fn apply_top_p(logits: &mut [f32], p: f32) {
        if p >= 1.0 {
            return;
        }

        let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|&v| (v - max_val).exp()).sum();

        let mut prob_idx: Vec<(f32, usize)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| ((v - max_val).exp() / sum, i))
            .collect();

        prob_idx.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        let mut cumsum = 0.0f32;
        let mut cutoff = prob_idx.len();
        for (i, &(prob, _)) in prob_idx.iter().enumerate() {
            cumsum += prob;
            if cumsum >= p {
                cutoff = i + 1;
                break;
            }
        }

        for &(_, idx) in &prob_idx[cutoff..] {
            logits[idx] = f32::NEG_INFINITY;
        }
    }

    /// Like `apply_top_p` but reuses a caller-provided sort buffer.
    pub fn apply_top_p_buffered(
        logits: &mut [f32],
        p: f32,
        sort_buf: &mut Vec<(f32, usize)>,
    ) {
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

    /// Sample from a categorical distribution defined by logits.
    pub fn sample_categorical<R: Rng>(logits: &[f32], rng: &mut R) -> u32 {
        let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|&v| (v - max_val).exp()).sum();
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

    #[cfg(test)]
    pub fn compute_log_probs(logits: &[f32]) -> Vec<f32> {
        let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let log_sum_exp = logits
            .iter()
            .map(|&v| (v - max_val).exp())
            .sum::<f32>()
            .ln()
            + max_val;
        logits.iter().map(|&v| v - log_sum_exp).collect()
    }

    #[cfg(test)]
    pub fn top_n_indices(values: &[f32], n: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..values.len()).collect();
        idx.sort_unstable_by(|&a, &b| values[b].total_cmp(&values[a]));
        idx.truncate(n);
        idx
    }
}
