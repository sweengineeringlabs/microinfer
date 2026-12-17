use crate::builder::error::BuilderError;
use crate::traits::{Throttle, ThrottleSvc};

/// Builder contract for [`ThrottleSvc`].
///
/// ```compile_fail
/// use microinfer_throttle_api::ThrottleBuilder;
/// fn bad<B: ThrottleBuilder>(b: B) {
///     let _ = b.with_throttle(42u32);
/// }
/// ```
pub trait ThrottleBuilder: Sized {
    /// Installed [`Throttle`] slot type.
    type Throttle: Throttle;
    /// Type-changing builder state after attaching a [`Throttle`].
    type WithThrottle<T: Throttle>: ThrottleBuilder<Throttle = T>;

    /// Attach a [`Throttle`] capability.
    fn with_throttle<T: Throttle>(self, throttle: T) -> Self::WithThrottle<T>;

    /// Build and validate the assembled [`ThrottleSvc`].
    fn build(self) -> Result<impl ThrottleSvc, BuilderError>;
}
