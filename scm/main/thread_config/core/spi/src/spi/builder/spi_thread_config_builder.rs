use microinfer_thread_config_api::{BuilderError, ThreadConfig, ThreadConfigBuilder, ThreadConfigSvc};

use super::super::svc::SpiThreadConfigSvc;

/// Standard [`ThreadConfigBuilder`] implementation.
pub(crate) struct SpiThreadConfigBuilder<C: ThreadConfig>(C);

impl<C: ThreadConfig> From<C> for SpiThreadConfigBuilder<C> {
    fn from(config: C) -> Self {
        Self(config)
    }
}

impl<C: ThreadConfig> ThreadConfigBuilder for SpiThreadConfigBuilder<C> {
    type ThreadConfig = C;
    type WithThreadConfig<C2: ThreadConfig> = SpiThreadConfigBuilder<C2>;

    fn with_thread_config<C2: ThreadConfig>(self, config: C2) -> Self::WithThreadConfig<C2> {
        SpiThreadConfigBuilder(config)
    }

    fn build(self) -> Result<impl ThreadConfigSvc, BuilderError> {
        let _ = self.0;
        Ok(SpiThreadConfigSvc)
    }
}
