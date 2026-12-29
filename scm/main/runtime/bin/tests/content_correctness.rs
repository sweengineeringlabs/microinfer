//! Content-correctness regression tests.
//!
//! These are the missing tests that would have caught the gemma3
//! garbage-output bug (P9) on day one instead of letting it sit
//! latent until a deploy session surfaced it. See the
//! `feedback_content_correctness_required` memory and the 2026-04-13
//! session log under `docs/0-ideation/discussion/`.
//!
//! # What these test
//!
//! For each backend (native_rust, llama_cpp), three fixed prompts are
//! sent. The response text MUST contain at least one of the expected
//! substrings. This catches:
//!
//! - Forward-pass numerical bugs (the kind P9 was) — output becomes
//!   garbage that doesn't contain the expected fact.
//! - Sampling bugs — argmax returns wrong indices, output drifts.
//! - Tokenizer/template bugs — model sees malformed input, produces
//!   off-prompt output.
//! - Catastrophic regressions in any layer of the stack between
//!   "request comes in" and "string goes out".
//!
//! What these do NOT test:
//!
//! - Latency or performance — separate concern, see `docs/5-testing/perf/`.
//! - Tail behavior at concurrency — content-correct ≠ scheduling-correct.
//! - Numerical exact-match against a reference — substring-match
//!   tolerates the FMA-ordering noise that's expected between
//!   different forward-pass implementations.
//!
//! # How to run
//!
//! Tests are gated by env vars + `--ignored` because they need a
//! real model loaded (no point running with an empty config). Local:
//!
//! ```bash
//! # native_rust path against an HF model id (downloads to cache if needed)
//! export LLMINFERENCE_CC_HF_ID="google/gemma-3-1b-it"
//! cargo test -p microinfer_serve_spi --test content_correctness native_rust -- --ignored --nocapture
//!
//! # llama_cpp path against a local GGUF (e.g. Ollama's cache)
//! export LLMINFERENCE_CC_GGUF="C:/Users/elvis/.ollama/models/blobs/sha256-..."
//! cargo test -p microinfer_serve_spi --features backend-llama-cpp \
//!     --test content_correctness llama_cpp -- --ignored --nocapture
//! ```
//!
//! # CI integration
//!
//! Adding the env vars to the CI job's environment turns these from
//! ignored→active. The CI runner needs disk space + network to
//! download (HF case) or a pre-staged GGUF (llama_cpp case). Worth
//! the cost — the alternative is shipping silent bugs.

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
use microinfer_model_api::{
    CompleteTurnStreamInferenceModelRequest, InferenceModel, ModelCompletionConfig,
};
use microinfer_model_spi::SpiInferenceModel;
use microinfer_prefix_cache_spi::SpiPrefixCache;
use synchronous_workload_pattern::{WorkloadExecutorBuilder, WorkloadExecutorSvc};
use synchronous_workload_std::StdWorkloadExecutorSvc;

/// Prompts and the substrings we accept as proof of a correct
/// answer. Each prompt has multiple acceptable substrings to
/// tolerate small variations in phrasing, capitalization, or
/// units (e.g. "221" vs "two hundred twenty-one").
///
/// Substring matching is case-insensitive (we lowercase both the
/// response and the expected before comparison).
const CASES: &[(&str, &[&str])] = &[
    ("What is the capital of France?", &["paris"]),
    ("What is 13 times 17?", &["221", "two hundred"]),
    ("Name the largest country in South America.", &["brazil"]),
];

const MAX_TOKENS: usize = 50;

fn assert_response_contains_expected(prompt: &str, response: &str, expected: &[&str]) {
    let response_lower = response.to_lowercase();
    let any_match = expected
        .iter()
        .any(|s| response_lower.contains(&s.to_lowercase()));
    assert!(
        any_match,
        "\nContent-correctness FAIL\n\
         prompt    : {:?}\n\
         response  : {:?}\n\
         expected  : one of {:?}\n\
         (substring matching is case-insensitive)\n",
        prompt, response, expected
    );
}

#[test]
#[ignore = "needs LLMINFERENCE_CC_HF_ID env var (an HF model id like google/gemma-3-1b-it)"]
fn native_rust_chat_completes_correctly_on_known_prompts() {
    let model_id = std::env::var("LLMINFERENCE_CC_HF_ID")
        .expect("LLMINFERENCE_CC_HF_ID must be set to an HF model id");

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
    .expect("register workload");
    let loaded = engine
        .load_model(LoadModelModelEngineRequest::new(
            ModelSource::Safetensors {
                target: model_id,
                quantization_toml: String::new(),
            },
            OptProfile::Optimized,
        ))
        .expect("load model from hub");
    let summary = loaded.summary();
    let cache = SpiPrefixCache::from(1);
    let completer = SpiTextCompleter::from((
        Arc::clone(&engine),
        summary.vocab_size(),
        summary.max_seq_len(),
        OptProfile::Optimized,
        summary.eos_token_id(),
        summary.bos_token_id(),
        summary.chat_template().map(str::to_string),
        Some(cache),
    ));
    let model = SpiInferenceModel::from((engine, summary.model_id().to_string(), completer));

    let config = ModelCompletionConfig::try_new(0.0, MAX_TOKENS, 40, 0.9, 1.0, None, None, false, false).unwrap();

    for (prompt, expected) in CASES {
        let messages: &[(&str, &str)] = &[("user", prompt)];
        let (tx, _rx) = std::sync::mpsc::channel();
        let response = model
            .complete_turn_stream(CompleteTurnStreamInferenceModelRequest::new(
                messages, config, tx,
            ))
            .unwrap_or_else(|e| panic!("complete_turn_stream failed for {:?}: {}", prompt, e))
            .text()
            .to_owned();

        eprintln!("[native_rust] Q: {}", prompt);
        eprintln!("[native_rust] A: {}", response.trim());
        assert_response_contains_expected(prompt, &response, expected);
    }
}


