use microinfer_thread_config_api::{ThreadConfigBuilder, ThreadConfigSvc};
use microinfer_thread_config_std::{StdThreadConfig, StdThreadConfigSvc};

#[test]
fn test_builder() {
    assert!(StdThreadConfigSvc::builder(StdThreadConfig::from(2)).build().is_ok());
}
