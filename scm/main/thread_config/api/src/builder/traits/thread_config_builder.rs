use crate::traits::ThreadConfig;

/// Builder contract for [`ThreadConfig`].
pub trait ThreadConfigBuilder: Sized {
    /// Build the assembled [`ThreadConfig`].
    fn build(self) -> impl ThreadConfig;
}
