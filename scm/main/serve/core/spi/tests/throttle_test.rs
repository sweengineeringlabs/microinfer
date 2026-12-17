use microinfer_serve_spi::Throttle;

#[test]
fn test_throttle_contract_happy() {
    let _: fn(&dyn Throttle) -> usize = |t| t.capacity();
}
