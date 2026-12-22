use microinfer_thread_config_api::{ThreadConfigBuilder, ThreadConfigSvc};
use microinfer_thread_config_spi::{SpiThreadConfig, SpiThreadConfigSvc};

#[test]
fn test_builder_int() {
    { let svc = SpiThreadConfigSvc::builder(SpiThreadConfig::from(2)).build(); assert!(std::mem::size_of_val(&svc) > 0); }
}
