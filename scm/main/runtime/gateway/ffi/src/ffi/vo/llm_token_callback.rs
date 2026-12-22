use std::os::raw::{c_char, c_void};

/// Callback invoked for each generated token. Receives:
///
/// - `piece`: NUL-terminated UTF-8 string, the decoded token text.
///   Valid ONLY for the duration of this callback — copy it if you need
///   to keep it.
/// - `user_data`: the opaque pointer passed to `llminference_complete_stream`.
///
/// Return `true` to keep generating, `false` to stop early. Panics in
/// the callback are caught and converted to "stop generation."
pub type LlmTokenCallback =
    extern "C" fn(piece: *const c_char, user_data: *mut c_void) -> bool;


