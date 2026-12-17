use microinfer_thread_config_api::{ThreadConfig, ThreadConfigBuilder, ThreadConfigSvc};

use super::super::builder::StdThreadConfigBuilder;

/// Standard [`ThreadConfigSvc`] implementation.
pub struct StdThreadConfigSvc;

impl ThreadConfigSvc for StdThreadConfigSvc {
    fn builder<C: ThreadConfig>(config: C) -> impl ThreadConfigBuilder<ThreadConfig = C> {
        StdThreadConfigBuilder::from(config)
    }
}
