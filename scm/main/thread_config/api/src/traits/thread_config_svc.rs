use crate::builder::ThreadConfigBuilder;
use crate::traits::ThreadConfig;

/// Root service facade for `thread_config`.
pub trait ThreadConfigSvc {
    /// Construct a builder starting from a [`ThreadConfig`] implementation.
    fn builder<C: ThreadConfig>(config: C) -> impl ThreadConfigBuilder<ThreadConfig = C>;
}
