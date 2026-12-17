/// Logit-level constraint for tool-call emission during decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallConstraint {
    /// Mask EOS / end-of-turn tokens while a `<tool_call>` block is open and
    /// not yet closed with `</tool_call>`.
    pub enforce_tag_closure: bool,
    /// Mask EOS / end-of-turn tokens until at least one complete
    /// `<tool_call>...</tool_call>` block has been emitted.
    pub require_tool_call: bool,
}
