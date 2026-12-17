/// Error codes returned by every FFI function. Zero is success.
#[repr(C)]
pub enum LlmError {
    Ok = 0,
    /// A pointer argument was null or a string wasn't valid UTF-8.
    InvalidInput = 1,
    /// Config load, model download, or weight load failed.
    LoadFailed = 2,
    /// Tokenization or generation returned an error.
    Runtime = 3,
    /// A Rust panic was caught at the FFI boundary.
    Panic = 4,
    /// Internal error (should not happen in normal operation).
    Internal = 5,
    /// The handle was destroyed (via `llminference_destroy`). Any call that
    /// observes this should treat the handle as gone and not retry.
    Destroyed = 6,
}


