use microinfer_thread_config_api::{ThreadConfig, ThreadConfigBuilder, ThreadConfigSvc};
use microinfer_thread_config_spi::{SpiThreadConfig, SpiThreadConfigSvc};

#[test]
fn test_build_int() {
    let built = SpiThreadConfigSvc::builder(SpiThreadConfig::from(2)).build();
    assert_eq!(built.num_threads(), 2);
}
