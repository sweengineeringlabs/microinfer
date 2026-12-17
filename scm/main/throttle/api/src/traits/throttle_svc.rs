use crate::builder::ThrottleBuilder;
use crate::traits::Throttle;

/// Root service facade for `throttle`.
pub trait ThrottleSvc {
    /// Construct a builder starting from a [`Throttle`] implementation.
    fn builder<T: Throttle>(throttle: T) -> impl ThrottleBuilder<Throttle = T>;
}
