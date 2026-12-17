use microinfer_thread_config_api::{ThreadConfigBuilder, ThreadConfigSvc};
use microinfer_thread_config_std::{StdThreadConfig, StdThreadConfigSvc};

#[test]
fn test_with_thread_config() {
    let b = StdThreadConfigSvc::builder(StdThreadConfig::from(1))
        .with_thread_config(StdThreadConfig::from(2));
    assert!(b.build().is_ok());
}

#[test]
fn test_build() {
    assert!(StdThreadConfigSvc::builder(StdThreadConfig::from(2)).build().is_ok());
}
