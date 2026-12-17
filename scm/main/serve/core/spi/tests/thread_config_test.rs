use microinfer_serve_spi::ThreadConfig;

#[test]
fn test_thread_config_contract_happy() {
    let _: fn(&dyn ThreadConfig) -> usize = |tc| tc.num_threads();
}
