use crate::builder::ThrottleBuilder;
use crate::traits::Throttle;

/// Root service facade for `throttle`.
pub trait ThrottleSvc: Send + Sync {
    /// Construct a builder starting from a [`Throttle`] implementation.
    fn builder<T: Throttle + 'static>(throttle: T) -> impl ThrottleBuilder;
}
