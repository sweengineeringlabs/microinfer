use microinfer_thread_config_api::{ThreadConfigBuilder, ThreadConfigSvc};
use microinfer_thread_config_spi::{SpiThreadConfig, SpiThreadConfigSvc};

#[test]
fn test_with_thread_config() {
    let b = SpiThreadConfigSvc::builder(SpiThreadConfig::from(1))
        .with_thread_config(SpiThreadConfig::from(2));
    assert!(b.build().is_ok());
}

#[test]
fn test_build() {
    assert!(SpiThreadConfigSvc::builder(SpiThreadConfig::from(2)).build().is_ok());
}
