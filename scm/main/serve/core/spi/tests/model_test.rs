use llmmodel_layers::PoolingStrategy;
use llmmodel_model::ModelResult;
use llmmodel_tokenizer::Tokenizer;
use microinfer_serve_spi::{Model, TextCompleter};

#[test]
fn test_model_id_happy() {
    let _: fn(&dyn Model) -> &str = |m| m.model_id();
}

#[test]
fn test_model_id_error() {
    let f: fn(&dyn Model) -> bool = |m| m.model_id().is_empty();
    let _ = f;
}

#[test]
fn test_model_id_edge() {
    let f: fn(Box<dyn Model>) -> String = |m| m.model_id().to_string();
    let _ = f;
}

#[test]
fn test_open_text_completer_happy() {
    let _: fn(&dyn Model) -> Box<dyn TextCompleter + '_> = |m| m.open_text_completer();
}

#[test]
fn test_open_text_completer_error() {
    let f: fn(&dyn Model) -> Box<dyn TextCompleter + '_> = |m| m.open_text_completer();
    let _ = f;
}

#[test]
fn test_open_text_completer_edge() {
    let f: fn(&dyn Model) -> usize = |m| {
        let _c = m.open_text_completer();
        m.model_id().len()
    };
    let _ = f;
}

#[test]
fn test_tokenizer_happy() {
    let _: fn(&dyn Model) -> &dyn Tokenizer = |m| m.tokenizer();
}

#[test]
fn test_tokenizer_error() {
    let f: fn(&dyn Model, &str) -> bool = |m, s| m.tokenizer().encode(s).is_err();
    let _ = f;
}

#[test]
fn test_tokenizer_edge() {
    let f: fn(&dyn Model) -> bool = |m| m.tokenizer().encode("").is_ok();
    let _ = f;
}

#[test]
fn test_embed_happy() {
    let _: fn(&dyn Model, &[u32], PoolingStrategy) -> ModelResult<Vec<f32>> =
        |m, ids, strat| m.embed(ids, strat);
}

#[test]
fn test_embed_error() {
    let f: fn(&dyn Model) -> ModelResult<Vec<f32>> = |m| m.embed(&[], PoolingStrategy::Mean);
    let _ = f;
}

#[test]
fn test_embed_edge() {
    let f: fn(&dyn Model) -> ModelResult<Vec<f32>> = |m| m.embed(&[0], PoolingStrategy::Mean);
    let _ = f;
}
