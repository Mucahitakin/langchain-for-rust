//! Tool results.

use serde::{Deserialize, Serialize};

/// The result of a tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolMessage {
    /// Identifier of the call this answers.
    pub tool_call_id: String,
    /// Name of the tool that ran.
    pub name: String,
    /// Output shown to the model.
    pub content: String,
    /// Whether the call failed.
    #[serde(default)]
    pub is_error: bool,
}
