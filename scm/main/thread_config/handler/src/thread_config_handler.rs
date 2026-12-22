use microinfer_thread_config_api::{ThreadConfig, ThreadConfigBuilder, ThreadConfigSvc};

/// Stateless dispatch handler for thread pool configuration.
pub struct ThreadConfigHandler;

impl ThreadConfigHandler {
    /// Configure and apply the thread pool through any [`ThreadConfigSvc`] implementation.
    #[tracing::instrument(skip_all, err, fields(domain = "thread_config", op = "apply"))]
    pub fn apply<S: ThreadConfigSvc, C: ThreadConfig + 'static>(config: C) -> Result<(), String> {
        let built = <S as ThreadConfigSvc>::builder(config).build();
        let outcome = built.apply();
        match &outcome {
            Ok(()) => tracing::debug!(domain = "thread_config", op = "apply", status = "ok"),
            Err(err) => tracing::error!(domain = "thread_config", op = "apply", error = %err, status = "err"),
        }
        outcome
    }
}
