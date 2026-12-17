use microinfer_thread_config_api::{BuilderError, ThreadConfig, ThreadConfigBuilder, ThreadConfigSvc};
use microinfer_thread_config_spi::{SpiThreadConfig, SpiThreadConfigSvc};

/// Entry point for constructing a [`ThreadConfig`] or [`ThreadConfigSvc`].
pub struct ThreadConfigHandler;

impl ThreadConfigHandler {
    /// Create a [`ThreadConfig`] for the given thread count.
    pub fn with_threads(num_threads: usize) -> impl ThreadConfig {
        SpiThreadConfig::from(num_threads)
    }

    /// Assemble a [`ThreadConfigSvc`] from a [`ThreadConfig`].
    pub fn build_service<C: ThreadConfig>(config: C) -> Result<impl ThreadConfigSvc, BuilderError> {
        SpiThreadConfigSvc::builder(config).build()
    }
}
