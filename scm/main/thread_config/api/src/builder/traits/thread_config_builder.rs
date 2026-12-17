use crate::builder::error::BuilderError;
use crate::traits::{ThreadConfig, ThreadConfigSvc};

/// Builder contract for [`ThreadConfigSvc`].
///
/// ```compile_fail
/// use microinfer_thread_config_api::ThreadConfigBuilder;
/// fn bad<B: ThreadConfigBuilder>(b: B) {
///     let _ = b.with_thread_config(42u32);
/// }
/// ```
pub trait ThreadConfigBuilder: Sized {
    /// Installed [`ThreadConfig`] slot type.
    type ThreadConfig: ThreadConfig;
    /// Type-changing builder state after attaching a [`ThreadConfig`].
    type WithThreadConfig<C: ThreadConfig>: ThreadConfigBuilder<ThreadConfig = C>;

    /// Attach a [`ThreadConfig`] capability.
    fn with_thread_config<C: ThreadConfig>(self, config: C) -> Self::WithThreadConfig<C>;

    /// Build and validate the assembled [`ThreadConfigSvc`].
    fn build(self) -> Result<impl ThreadConfigSvc, BuilderError>;
}
