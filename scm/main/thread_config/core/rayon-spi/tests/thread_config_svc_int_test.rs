use microinfer_thread_config_api::{ThreadConfigBuilder, ThreadConfigSvc};
use microinfer_thread_config_spi::{SpiThreadConfig, SpiThreadConfigSvc};

#[test]
fn test_builder_int() {
    assert!(SpiThreadConfigSvc::builder(SpiThreadConfig::from(2)).build().is_ok());
}
