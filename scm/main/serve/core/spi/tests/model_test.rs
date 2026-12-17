use microinfer_serve_spi::Model;

#[test]
fn test_model_contract_happy() {
    let _: fn(&dyn Model) -> usize = |m| m.vocab_size();
}
