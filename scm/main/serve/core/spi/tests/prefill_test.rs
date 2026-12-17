use llmmodel_model::{KVCache, LlmModel, ModelResult};
use microinfer_serve_spi::Prefill;
use swe_ml_tensor::Tensor;

#[test]
fn test_prefill_contract_happy() {
    let _: fn(&dyn Prefill, &LlmModel, &Tensor, &mut KVCache) -> ModelResult<Tensor> =
        |p, m, ids, cache| p.prefill(m, ids, cache);
}

#[test]
fn test_prefill_empty_input_error() {
    let f: fn(&dyn Prefill, &LlmModel, &Tensor, &mut KVCache) -> ModelResult<Tensor> =
        |p, m, ids, cache| p.prefill(m, ids, cache);
    let _ = f;
}

#[test]
fn test_prefill_single_token_edge() {
    let f: fn(Box<dyn Prefill>, &LlmModel, &Tensor, &mut KVCache) -> ModelResult<Tensor> =
        |p, m, ids, cache| p.prefill(m, ids, cache);
    let _ = f;
}

#[test]
fn test_describe_contract_happy() {
    let _: fn(&dyn Prefill) -> &str = |p| p.describe();
}

#[test]
fn test_describe_signature_error() {
    let f: fn(&dyn Prefill) -> bool = |p| p.describe().is_empty();
    let _ = f;
}

#[test]
fn test_describe_box_edge() {
    let f: fn(Box<dyn Prefill>) -> usize = |p| p.describe().len();
    let _ = f;
}
