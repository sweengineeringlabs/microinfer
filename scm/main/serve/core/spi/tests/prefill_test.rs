use microinfer_serve_spi::Prefill;

#[test]
fn test_prefill_contract_happy() {
    let _: fn(&dyn Prefill) -> &str = |p| p.name();
}
