//! Tool results.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The result of a tool call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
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
    /// Data kept with the result but never sent to the model, LangChain's
    /// `artifact` (from tools with `response_format="content_and_artifact"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<Value>,
}
