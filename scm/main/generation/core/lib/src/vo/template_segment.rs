/// A segment of a chat template: either a special token (looked up by name),
/// a special token with a known ID, or plain text (encoded normally by the tokenizer).
pub enum TemplateSegment {
    Special(String),
    /// Special token with a known ID (bypasses tokenizer lookup).
    SpecialId(u32),
    Text(String),
}
