use microinfer_thread_config_api::ThreadConfig;
use microinfer_thread_config_spi::SpiThreadConfig;

/// Stateless dispatch handler for thread pool configuration.
pub struct ThreadConfigHandler;

impl ThreadConfigHandler {
    /// Configure and apply the thread pool for the given thread count.
    pub fn apply(num_threads: usize) -> Result<(), String> {
        SpiThreadConfig::from(num_threads).apply()
    }
}
