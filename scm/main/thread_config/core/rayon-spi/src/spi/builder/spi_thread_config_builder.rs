use microinfer_thread_config_api::{ThreadConfig, ThreadConfigBuilder};

/// Standard [`ThreadConfigBuilder`] implementation.
pub(crate) struct SpiThreadConfigBuilder<C: ThreadConfig>(C);

impl<C: ThreadConfig> From<C> for SpiThreadConfigBuilder<C> {
    fn from(config: C) -> Self {
        Self(config)
    }
}

impl<C: ThreadConfig> ThreadConfigBuilder for SpiThreadConfigBuilder<C> {
    fn build(self) -> impl ThreadConfig {
        self.0
    }
}
