use crate::builder::ThreadConfigBuilder;
use crate::traits::ThreadConfig;

/// Root service facade for `thread_config`.
pub trait ThreadConfigSvc: Send + Sync {
    /// Construct a builder starting from a [`ThreadConfig`] implementation.
    fn builder<C: ThreadConfig + 'static>(config: C) -> impl ThreadConfigBuilder;
}
