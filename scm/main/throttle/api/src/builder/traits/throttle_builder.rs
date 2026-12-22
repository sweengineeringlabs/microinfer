use crate::traits::Throttle;

/// Builder contract for [`Throttle`].
pub trait ThrottleBuilder: Sized {
    /// Build the assembled [`Throttle`].
    fn build(self) -> impl Throttle;
}
