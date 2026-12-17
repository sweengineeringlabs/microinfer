use crate::error::{GenerationError, GenerationResult};

/// Logit-level constraint for tool-call emission during decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallConstraint {
    /// Mask EOS / end-of-turn tokens while a `<tool_call>` block is open and
    /// not yet closed with `</tool_call>`.
    enforce_tag_closure: bool,
    /// Mask EOS / end-of-turn tokens until at least one complete
    /// `<tool_call>...</tool_call>` block has been emitted.
    require_tool_call: bool,
}

impl ToolCallConstraint {
    /// Create a tool-call decode constraint.
    pub fn try_new(enforce_tag_closure: bool, require_tool_call: bool) -> GenerationResult<Self> {
        if require_tool_call && !enforce_tag_closure {
            return Err(GenerationError::Generation(
                "require_tool_call requires enforce_tag_closure".into(),
            ));
        }
        Ok(Self {
            enforce_tag_closure,
            require_tool_call,
        })
    }

    /// Whether open `<tool_call>` tags must be closed before EOS.
    pub fn enforce_tag_closure(&self) -> bool {
        self.enforce_tag_closure
    }

    /// Whether at least one complete `<tool_call>` block is required before EOS.
    pub fn require_tool_call(&self) -> bool {
        self.require_tool_call
    }
}
