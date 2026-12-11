//! The Agent Client Protocol messages this server reads and writes.
//!
//! Field names are those of the wire format (camelCase, `_meta`), as the
//! Python `acp.schema` models serialize them `by_alias`. Optional fields that
//! are unset are left out, as `exclude_none` does.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// The protocol version this server speaks, Python's `acp.PROTOCOL_VERSION`.
pub const PROTOCOL_VERSION: u64 = 1;

/// A block of content in a prompt or an update, Python's `ContentBlock` union.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    /// Text, `TextContentBlock`.
    Text(TextContent),
    /// An image, `ImageContentBlock`.
    Image(ImageContent),
    /// Audio, `AudioContentBlock`.
    Audio(AudioContent),
    /// A link to a resource, `ResourceContentBlock`.
    ResourceLink(ResourceLink),
    /// A resource sent along, `EmbeddedResourceContentBlock`.
    Resource(EmbeddedResource),
}

impl ContentBlock {
    /// A text block.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(TextContent { text: text.into(), annotations: None, meta: None })
    }
}

/// The fields of a text block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextContent {
    /// The text.
    pub text: String,
    /// Hints for the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Value>,
    /// Extra data.
    #[serde(default, rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
}

/// The fields of an image block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageContent {
    /// Base64 data.
    pub data: String,
    /// Its MIME type.
    #[serde(rename = "mimeType")]
    pub mime_type: String,
    /// Where it came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    /// Hints for the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Value>,
    /// Extra data.
    #[serde(default, rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
}

/// The fields of an audio block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioContent {
    /// Base64 data.
    pub data: String,
    /// Its MIME type.
    #[serde(rename = "mimeType")]
    pub mime_type: String,
    /// Hints for the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Value>,
    /// Extra data.
    #[serde(default, rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
}

/// The fields of a resource link block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourceLink {
    /// Its name.
    pub name: String,
    /// Where it is.
    pub uri: String,
    /// What it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Its MIME type.
    #[serde(default, rename = "mimeType", skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    /// Its size in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<i64>,
    /// Its title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Hints for the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Value>,
    /// Extra data.
    #[serde(default, rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
}

/// The fields of an embedded resource block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddedResource {
    /// The resource.
    pub resource: ResourceContents,
    /// Hints for the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Value>,
    /// Extra data.
    #[serde(default, rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
}

/// The contents of an embedded resource: text or a blob.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResourceContents {
    /// `TextResourceContents`.
    Text {
        /// The text.
        text: String,
        /// Where it is.
        uri: String,
        /// Its MIME type.
        #[serde(default, rename = "mimeType", skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
    /// `BlobResourceContents`.
    Blob {
        /// Base64 data.
        blob: String,
        /// Where it is.
        uri: String,
        /// Its MIME type.
        #[serde(default, rename = "mimeType", skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
    },
}

/// What a session update reports, Python's `SessionNotification.update`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "sessionUpdate", rename_all = "snake_case")]
pub enum SessionUpdate {
    /// Part of a user message, `UserMessageChunk`.
    UserMessageChunk(ContentChunk),
    /// Part of the agent's reply, `AgentMessageChunk`.
    AgentMessageChunk(ContentChunk),
    /// Part of the agent's reasoning, `AgentThoughtChunk`.
    AgentThoughtChunk(ContentChunk),
    /// A tool call starts, `ToolCallStart`.
    ToolCall(ToolCallUpdate),
    /// A tool call changes, `ToolCallProgress`.
    ToolCallUpdate(ToolCallUpdate),
    /// The plan, `AgentPlanUpdate`.
    Plan(Plan),
}

/// A piece of a message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContentChunk {
    /// The content.
    pub content: ContentBlock,
    /// The message it belongs to.
    #[serde(default, rename = "messageId", skip_serializing_if = "Option::is_none")]
    pub message_id: Option<String>,
}

impl ContentChunk {
    /// A chunk without a message id.
    pub fn new(content: ContentBlock) -> Self {
        Self { content, message_id: None }
    }
}

/// A plan, `Plan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// Its entries.
    pub entries: Vec<PlanEntry>,
}

/// An entry of a plan, `PlanEntry`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanEntry {
    /// What to do.
    pub content: String,
    /// `high`, `medium` or `low`.
    pub priority: String,
    /// `pending`, `in_progress` or `completed`.
    pub status: String,
}

/// A tool call or a change of it: Python's `ToolCall`, `ToolCallUpdate`,
/// `ToolCallStart` and `ToolCallProgress` share these fields.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolCallUpdate {
    /// The call.
    #[serde(rename = "toolCallId")]
    pub tool_call_id: String,
    /// What to show.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// `read`, `edit`, `search`, `execute`, `other`, ...
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// `pending`, `in_progress`, `completed` or `failed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// What it produced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<Vec<ToolCallContent>>,
    /// Files it touches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locations: Option<Vec<ToolCallLocation>>,
    /// Its arguments.
    #[serde(default, rename = "rawInput", skip_serializing_if = "Option::is_none")]
    pub raw_input: Option<Value>,
    /// Its result.
    #[serde(default, rename = "rawOutput", skip_serializing_if = "Option::is_none")]
    pub raw_output: Option<Value>,
}

/// Content of a tool call.
// A wire type built once per update; boxing would only complicate its use.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolCallContent {
    /// `ContentToolCallContent`.
    Content {
        /// The content.
        content: ContentBlock,
    },
    /// `FileEditToolCallContent`.
    Diff {
        /// The file.
        path: String,
        /// The text after.
        #[serde(rename = "newText")]
        new_text: String,
        /// The text before.
        #[serde(default, rename = "oldText", skip_serializing_if = "Option::is_none")]
        old_text: Option<String>,
    },
}

/// A file a tool call touches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallLocation {
    /// The file.
    pub path: String,
    /// The line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u64>,
}

/// A choice offered in a permission request, `PermissionOption`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PermissionOption {
    /// What the client sends back.
    #[serde(rename = "optionId")]
    pub option_id: String,
    /// What to show.
    pub name: String,
    /// `allow_once`, `allow_always`, `reject_once` or `reject_always`.
    pub kind: String,
}

impl PermissionOption {
    /// An option.
    pub fn new(option_id: &str, name: impl Into<String>, kind: &str) -> Self {
        Self { option_id: option_id.into(), name: name.into(), kind: kind.into() }
    }
}

/// The answer to a permission request, `RequestPermissionResponse`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestPermissionResponse {
    /// The user's decision.
    pub outcome: PermissionOutcome,
}

/// The user's decision on a permission request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum PermissionOutcome {
    /// The prompt was cancelled, `DeniedOutcome`.
    Cancelled,
    /// An option was chosen, `AllowedOutcome`.
    Selected {
        /// The option.
        #[serde(rename = "optionId")]
        option_id: String,
    },
}

/// A mode of a session, `SessionMode`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionMode {
    /// Its identifier.
    pub id: String,
    /// Its name.
    pub name: String,
    /// What it does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// The modes of a session, `SessionModeState`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionModeState {
    /// The current mode.
    #[serde(rename = "currentModeId")]
    pub current_mode_id: String,
    /// The modes to choose from.
    #[serde(rename = "availableModes")]
    pub available_modes: Vec<SessionMode>,
}

/// A select-type configuration option, `SessionConfigOptionSelect`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionConfigOption {
    /// Its identifier.
    pub id: String,
    /// Its name.
    pub name: String,
    /// What it does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// `mode` or `model`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    /// Always `select`.
    #[serde(rename = "type")]
    pub kind: String,
    /// The current choice.
    #[serde(rename = "currentValue")]
    pub current_value: String,
    /// The choices.
    pub options: Vec<SessionConfigSelectOption>,
}

/// A choice of a configuration option, `SessionConfigSelectOption`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionConfigSelectOption {
    /// What the client sends.
    pub value: String,
    /// What to show.
    pub name: String,
    /// What it means.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Why a prompt ended, `PromptResponse.stop_reason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The turn ended.
    EndTurn,
    /// The client cancelled it.
    Cancelled,
}

/// The answer to `session/prompt`, `PromptResponse`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptResponse {
    /// Why it ended.
    #[serde(rename = "stopReason")]
    pub stop_reason: StopReason,
}

/// The answer to `initialize`, `InitializeResponse`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InitializeResponse {
    /// The protocol version.
    #[serde(rename = "protocolVersion")]
    pub protocol_version: u64,
    /// What the agent supports.
    #[serde(rename = "agentCapabilities")]
    pub agent_capabilities: AgentCapabilities,
}

/// What the agent supports, as set by the server; unset fields are left out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentCapabilities {
    /// Whether `session/load` works.
    #[serde(rename = "loadSession")]
    pub load_session: bool,
    /// What prompts may contain.
    #[serde(rename = "promptCapabilities")]
    pub prompt_capabilities: PromptCapabilities,
}

/// What prompts may contain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptCapabilities {
    /// Images.
    pub image: bool,
}

/// The answer to `session/new`, `NewSessionResponse`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewSessionResponse {
    /// The new session.
    #[serde(rename = "sessionId")]
    pub session_id: String,
    /// Its modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modes: Option<SessionModeState>,
    /// Its configuration options.
    #[serde(default, rename = "configOptions", skip_serializing_if = "Option::is_none")]
    pub config_options: Option<Vec<SessionConfigOption>>,
}

/// The answer to `session/load`, `LoadSessionResponse`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadSessionResponse {
    /// Its modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modes: Option<SessionModeState>,
    /// Its configuration options.
    #[serde(default, rename = "configOptions", skip_serializing_if = "Option::is_none")]
    pub config_options: Option<Vec<SessionConfigOption>>,
}

/// The answer to `session/set_config_option`, `SetSessionConfigOptionResponse`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetSessionConfigOptionResponse {
    /// All options with their current values.
    #[serde(rename = "configOptions")]
    pub config_options: Vec<SessionConfigOption>,
}

/// A JSON-RPC error, Python's `acp.exceptions.RequestError`.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestError {
    /// The code.
    pub code: i64,
    /// The message.
    pub message: String,
    /// Details.
    pub data: Option<Value>,
}

impl RequestError {
    /// An error with this code, message, and data.
    pub fn new(code: i64, message: impl Into<String>, data: Option<Value>) -> Self {
        Self { code, message: message.into(), data }
    }

    /// `-32700 Parse error`.
    pub fn parse_error() -> Self {
        Self::new(-32700, "Parse error", None)
    }

    /// `-32600 Invalid request`.
    pub fn invalid_request() -> Self {
        Self::new(-32600, "Invalid request", None)
    }

    /// `-32601 Method not found`, with the method.
    pub fn method_not_found(method: &str) -> Self {
        Self::new(-32601, "Method not found", Some(serde_json::json!({ "method": method })))
    }

    /// `-32602 Invalid params`.
    pub fn invalid_params(data: Option<Value>) -> Self {
        Self::new(-32602, "Invalid params", data)
    }

    /// `-32603 Internal error`.
    pub fn internal_error(data: Option<Value>) -> Self {
        Self::new(-32603, "Internal error", data)
    }

    /// `-32002 Resource not found`, with the URI.
    pub fn resource_not_found(uri: Option<&str>) -> Self {
        Self::new(-32002, "Resource not found", uri.map(|uri| serde_json::json!({ "uri": uri })))
    }

    /// `-32800 Request cancelled`.
    pub fn request_cancelled() -> Self {
        Self::new(-32800, "Request cancelled", None)
    }

    /// An internal error for a failure that is not a protocol error, with
    /// its text as details, or the text itself when it is JSON, as Python's
    /// connection reports unexpected exceptions.
    pub fn from_failure(text: &str) -> Self {
        let data = serde_json::from_str::<Value>(text)
            .unwrap_or_else(|_| serde_json::json!({ "details": text }));
        Self::internal_error(Some(data))
    }

    /// The error object, `to_error_obj`: `data` is `null` when absent.
    pub fn to_error_obj(&self) -> Value {
        serde_json::json!({
            "code": self.code,
            "message": self.message,
            "data": self.data.clone().unwrap_or(Value::Null),
        })
    }
}

impl std::fmt::Display for RequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RequestError {}

impl From<langchain::Error> for RequestError {
    fn from(error: langchain::Error) -> Self {
        Self::from_failure(&error.to_string())
    }
}
