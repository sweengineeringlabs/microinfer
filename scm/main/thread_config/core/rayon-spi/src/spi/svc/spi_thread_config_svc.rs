use microinfer_thread_config_api::{ThreadConfig, ThreadConfigBuilder, ThreadConfigSvc};

use super::super::builder::SpiThreadConfigBuilder;

/// Standard [`ThreadConfigSvc`] implementation.
pub struct SpiThreadConfigSvc;

impl ThreadConfigSvc for SpiThreadConfigSvc {
    fn builder<C: ThreadConfig + 'static>(config: C) -> impl ThreadConfigBuilder {
        SpiThreadConfigBuilder::from(config)
    }
}
