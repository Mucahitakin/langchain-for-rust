//! Domain models of hook invocations and decisions, Python's
//! `deepagents_code.hooks.models.domain`.

use std::path::PathBuf;

use serde_json::{Map, Value, json};

/// A supported hook lifecycle event, Python's `HookEvent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HookEvent {
    /// `SessionStart`.
    SessionStart,
    /// `UserPromptSubmit`.
    UserPromptSubmit,
    /// `SessionEnd`.
    SessionEnd,
    /// `PermissionRequest`.
    PermissionRequest,
    /// `Notification`.
    Notification,
    /// `PreToolUse`.
    PreToolUse,
    /// `PostToolUse`.
    PostToolUse,
    /// `PostToolUseFailure`.
    PostToolUseFailure,
    /// `PreCompact`.
    PreCompact,
    /// `Stop`.
    Stop,
    /// `SubagentStart`.
    SubagentStart,
    /// `SubagentStop`.
    SubagentStop,
}

impl HookEvent {
    /// Every event, in Python's declaration order.
    pub const ALL: [Self; 12] = [
        Self::SessionStart,
        Self::UserPromptSubmit,
        Self::SessionEnd,
        Self::PermissionRequest,
        Self::Notification,
        Self::PreToolUse,
        Self::PostToolUse,
        Self::PostToolUseFailure,
        Self::PreCompact,
        Self::Stop,
        Self::SubagentStart,
        Self::SubagentStop,
    ];

    /// The wire name, such as `PreToolUse`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SessionStart => "SessionStart",
            Self::UserPromptSubmit => "UserPromptSubmit",
            Self::SessionEnd => "SessionEnd",
            Self::PermissionRequest => "PermissionRequest",
            Self::Notification => "Notification",
            Self::PreToolUse => "PreToolUse",
            Self::PostToolUse => "PostToolUse",
            Self::PostToolUseFailure => "PostToolUseFailure",
            Self::PreCompact => "PreCompact",
            Self::Stop => "Stop",
            Self::SubagentStart => "SubagentStart",
            Self::SubagentStop => "SubagentStop",
        }
    }

    /// The event of a wire name.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|event| event.as_str() == name)
    }

    /// Whether the server (the agent graph) originates the event, Python's
    /// `HookOwner.SERVER`.
    pub fn server_owned(self) -> bool {
        matches!(
            self,
            Self::PreToolUse
                | Self::PostToolUse
                | Self::PostToolUseFailure
                | Self::PreCompact
                | Self::Stop
                | Self::SubagentStart
                | Self::SubagentStop
        )
    }
}

/// Approval policy of the session, Python's `ApprovalMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ApprovalMode {
    /// `manual`.
    #[default]
    Manual,
    /// `auto`.
    Auto,
    /// `yolo`.
    Yolo,
}

impl ApprovalMode {
    /// Python's value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Auto => "auto",
            Self::Yolo => "yolo",
        }
    }

    /// Python's `coerce_approval_mode`: invalid values become `manual`.
    pub fn coerce(value: &str) -> Self {
        match value {
            "auto" => Self::Auto,
            "yolo" => Self::Yolo,
            _ => Self::Manual,
        }
    }

    /// The wire `permission_mode`, Python's `_permission_mode`.
    pub fn wire(self) -> &'static str {
        match self {
            Self::Manual => "default",
            Self::Auto => "auto",
            Self::Yolo => "bypassPermissions",
        }
    }
}

/// Why a session started, Python's `SessionStartCause`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionStartCause {
    /// `startup`.
    Startup,
    /// `resume`.
    Resume,
    /// `clear`.
    Clear,
    /// `compact`.
    Compact,
}

impl SessionStartCause {
    /// Python's value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Startup => "startup",
            Self::Resume => "resume",
            Self::Clear => "clear",
            Self::Compact => "compact",
        }
    }
}

/// Why a session ended, Python's `SessionEndCause`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionEndCause {
    /// `clear`.
    Clear,
    /// `resume`.
    Resume,
    /// `prompt_input_exit`.
    PromptInputExit,
    /// `other`.
    Other,
}

impl SessionEndCause {
    /// Python's value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Resume => "resume",
            Self::PromptInputExit => "prompt_input_exit",
            Self::Other => "other",
        }
    }
}

/// Why compaction was requested, Python's `CompactTrigger`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactTrigger {
    /// `manual`.
    Manual,
    /// `auto`.
    Auto,
}

impl CompactTrigger {
    /// Python's value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Auto => "auto",
        }
    }
}

/// dcode notifications with wire mappings, Python's `DcodeNotificationKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotificationKind {
    /// `permission_required` (wire `permission_prompt`).
    PermissionRequired,
    /// `agent_needs_input`.
    AgentNeedsInput,
    /// `agent_completed`.
    AgentCompleted,
    /// `cold_cache_warning`.
    ColdCacheWarning,
    /// `cache_expiring`.
    CacheExpiring,
}

impl NotificationKind {
    /// The wire `notification_type`, Python's `to_wire_notification_type`.
    pub fn wire(self) -> &'static str {
        match self {
            Self::PermissionRequired => "permission_prompt",
            Self::AgentNeedsInput => "agent_needs_input",
            Self::AgentCompleted => "agent_completed",
            Self::ColdCacheWarning => "cold_cache_warning",
            Self::CacheExpiring => "cache_expiring",
        }
    }
}

/// A native tool call, Python's `ToolCallData`.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCallData {
    /// Call id.
    pub id: String,
    /// Model-facing tool name.
    pub name: String,
    /// Arguments (a JSON object).
    pub args: Map<String, Value>,
    /// Owning MCP server, when known.
    pub mcp_server: Option<String>,
    /// Original MCP tool name, when known.
    pub mcp_tool: Option<String>,
}

impl ToolCallData {
    /// A call without MCP metadata.
    pub fn new(id: impl Into<String>, name: impl Into<String>, args: Map<String, Value>) -> Self {
        Self { id: id.into(), name: name.into(), args, mcp_server: None, mcp_tool: None }
    }
}

/// A resolved subagent, Python's `AgentIdentity`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentIdentity {
    /// Id.
    pub id: String,
    /// Name (the subagent type).
    pub name: String,
}

/// Context shared by every event, Python's `HookContext`.
#[derive(Debug, Clone, PartialEq)]
pub struct HookContext {
    /// Thread id (the wire `session_id`).
    pub thread_id: String,
    /// Working directory of the handlers.
    pub cwd: PathBuf,
    /// Current prompt id, a UUID.
    pub prompt_id: Option<String>,
    /// Approval mode.
    pub approval_mode: ApprovalMode,
    /// Model effort level.
    pub effort: Option<String>,
    /// Subagent identity.
    pub agent: Option<AgentIdentity>,
}

impl HookContext {
    /// A context with only the required fields.
    pub fn new(thread_id: impl Into<String>, cwd: impl Into<PathBuf>) -> Self {
        Self {
            thread_id: thread_id.into(),
            cwd: cwd.into(),
            prompt_id: None,
            approval_mode: ApprovalMode::Manual,
            effort: None,
            agent: None,
        }
    }
}

/// The event-specific payload of an invocation, Python's `HookDomainEvent`.
#[derive(Debug, Clone, PartialEq)]
pub enum DomainEvent {
    /// `SessionStart`.
    SessionStart {
        /// Cause.
        cause: SessionStartCause,
        /// Active model.
        model: Option<String>,
    },
    /// `UserPromptSubmit`.
    UserPromptSubmit {
        /// The prompt.
        prompt: String,
    },
    /// `SessionEnd`.
    SessionEnd {
        /// Cause.
        cause: SessionEndCause,
    },
    /// `PermissionRequest`.
    PermissionRequest {
        /// The call.
        call: ToolCallData,
    },
    /// `Notification`.
    Notification {
        /// Kind.
        kind: NotificationKind,
        /// Message.
        message: String,
        /// Title.
        title: Option<String>,
    },
    /// `PreToolUse`.
    PreToolUse {
        /// The call.
        call: ToolCallData,
    },
    /// `PostToolUse`.
    PostToolUse {
        /// The call.
        call: ToolCallData,
        /// JSON projection of the tool result.
        result: Value,
        /// Duration in milliseconds.
        duration_ms: Option<i64>,
    },
    /// `PostToolUseFailure`.
    PostToolUseFailure {
        /// The call.
        call: ToolCallData,
        /// Error text.
        error: String,
        /// Whether it was interrupted.
        is_interrupt: bool,
        /// Duration in milliseconds.
        duration_ms: Option<i64>,
    },
    /// `PreCompact`.
    PreCompact {
        /// Trigger.
        trigger: CompactTrigger,
        /// Custom instructions.
        custom_instructions: String,
    },
    /// `Stop`.
    Stop {
        /// Consecutive continuations so far.
        continuation_count: u32,
        /// Last assistant text.
        last_assistant_message: String,
    },
    /// `SubagentStart`.
    SubagentStart {
        /// The subagent.
        agent: AgentIdentity,
    },
    /// `SubagentStop`.
    SubagentStop {
        /// The subagent.
        agent: AgentIdentity,
        /// Consecutive continuations so far.
        continuation_count: u32,
        /// Last assistant text.
        last_assistant_message: String,
    },
}

impl DomainEvent {
    /// The event name.
    pub fn event(&self) -> HookEvent {
        match self {
            Self::SessionStart { .. } => HookEvent::SessionStart,
            Self::UserPromptSubmit { .. } => HookEvent::UserPromptSubmit,
            Self::SessionEnd { .. } => HookEvent::SessionEnd,
            Self::PermissionRequest { .. } => HookEvent::PermissionRequest,
            Self::Notification { .. } => HookEvent::Notification,
            Self::PreToolUse { .. } => HookEvent::PreToolUse,
            Self::PostToolUse { .. } => HookEvent::PostToolUse,
            Self::PostToolUseFailure { .. } => HookEvent::PostToolUseFailure,
            Self::PreCompact { .. } => HookEvent::PreCompact,
            Self::Stop { .. } => HookEvent::Stop,
            Self::SubagentStart { .. } => HookEvent::SubagentStart,
            Self::SubagentStop { .. } => HookEvent::SubagentStop,
        }
    }

    /// The tool call of tool events.
    pub fn call(&self) -> Option<&ToolCallData> {
        match self {
            Self::PermissionRequest { call }
            | Self::PreToolUse { call }
            | Self::PostToolUse { call, .. }
            | Self::PostToolUseFailure { call, .. } => Some(call),
            _ => None,
        }
    }
}

/// An event with its context, Python's `HookInvocation`.
#[derive(Debug, Clone, PartialEq)]
pub struct HookInvocation {
    /// Context.
    pub context: HookContext,
    /// Event.
    pub event: DomainEvent,
}

/// A structured diagnostic, Python's `HookDiagnostic`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HookDiagnostic {
    /// Code, such as `timeout`.
    pub code: String,
    /// `debug`, `warning`, or `error`.
    pub severity: String,
    /// Message.
    pub message: String,
    /// Handler id, `Event:group:handler`.
    pub handler_id: Option<String>,
    /// Field.
    pub field: Option<String>,
}

impl HookDiagnostic {
    /// A warning.
    pub fn warning(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            severity: "warning".into(),
            message: message.into(),
            handler_id: None,
            field: None,
        }
    }

    /// With a handler id.
    #[must_use]
    pub fn handler(mut self, id: &str) -> Self {
        self.handler_id = Some(id.into());
        self
    }

    /// With a field.
    #[must_use]
    pub fn field(mut self, field: &str) -> Self {
        self.field = Some(field.into());
        self
    }

    /// Python's `model_dump(mode="json")`.
    pub fn to_json(&self) -> Value {
        json!({
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "handler_id": self.handler_id,
            "field": self.field,
        })
    }
}

/// A permission result, Python's `PermissionEffect`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PermissionEffect {
    /// `allow`, `deny`, `ask`, or `none`.
    pub behavior: String,
    /// Reason.
    pub reason: Option<String>,
    /// Whether the batch is abandoned.
    pub interrupt: bool,
}

impl PermissionEffect {
    /// A behavior without reason.
    pub fn of(behavior: &str) -> Self {
        Self { behavior: behavior.into(), reason: None, interrupt: false }
    }

    /// Python's `model_dump(mode="json")`.
    pub fn to_json(&self) -> Value {
        json!({"behavior": self.behavior, "reason": self.reason, "interrupt": self.interrupt})
    }
}

impl Default for PermissionEffect {
    fn default() -> Self {
        Self::of("none")
    }
}

/// An event-specific decision, Python's `HookDecision` union in one struct:
/// fields an event does not have keep their defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct HookDecision {
    /// The event.
    pub event: HookEvent,
    /// `continue_processing`.
    pub continue_processing: bool,
    /// `stop_reason`.
    pub stop_reason: Option<String>,
    /// `user_notices`.
    pub user_notices: Vec<String>,
    /// `terminal_sequences`.
    pub terminal_sequences: Vec<String>,
    /// `diagnostics`.
    pub diagnostics: Vec<HookDiagnostic>,
    /// `context` (SessionStart, UserPromptSubmit, PreToolUse, PostToolUse*,
    /// SubagentStart, SubagentStop).
    pub context: Vec<String>,
    /// `feedback` (PostToolUse*, Stop).
    pub feedback: Vec<String>,
    /// `permission` (PermissionRequest, PreToolUse).
    pub permission: PermissionEffect,
    /// `updated_command` (PreToolUse).
    pub updated_command: Option<String>,
    /// `continue_loop` (Stop).
    pub continue_loop: bool,
    /// `suppress_original_prompt` (UserPromptSubmit).
    pub suppress_original_prompt: bool,
}

impl HookDecision {
    /// The neutral decision of an event.
    pub fn neutral(event: HookEvent) -> Self {
        Self {
            event,
            continue_processing: true,
            stop_reason: None,
            user_notices: Vec::new(),
            terminal_sequences: Vec::new(),
            diagnostics: Vec::new(),
            context: Vec::new(),
            feedback: Vec::new(),
            permission: PermissionEffect::default(),
            updated_command: None,
            continue_loop: false,
            suppress_original_prompt: false,
        }
    }

    /// Reads back [`to_json`](Self::to_json), Python's validation of the
    /// decision in a hook resume value; `None` when it is not one.
    pub fn from_json(value: &Value) -> Option<Self> {
        let object = value.as_object()?;
        let event = HookEvent::parse(object.get("event")?.as_str()?)?;
        let strings = |key: &str| -> Option<Vec<String>> {
            match object.get(key) {
                None => Some(Vec::new()),
                Some(items) => {
                    items.as_array()?.iter().map(|item| item.as_str().map(str::to_owned)).collect()
                }
            }
        };
        let text = |value: Option<&Value>| -> Option<Option<String>> {
            match value {
                None | Some(Value::Null) => Some(None),
                Some(Value::String(text)) => Some(Some(text.clone())),
                Some(_) => None,
            }
        };
        let flag = |key: &str, default: bool| -> Option<bool> {
            match object.get(key) {
                None => Some(default),
                Some(value) => value.as_bool(),
            }
        };
        let diagnostics = match object.get("diagnostics") {
            None => Vec::new(),
            Some(items) => items
                .as_array()?
                .iter()
                .map(|item| {
                    let item = item.as_object()?;
                    Some(HookDiagnostic {
                        code: item.get("code")?.as_str()?.to_owned(),
                        severity: item.get("severity")?.as_str()?.to_owned(),
                        message: item.get("message")?.as_str()?.to_owned(),
                        handler_id: text(item.get("handler_id"))?,
                        field: text(item.get("field"))?,
                    })
                })
                .collect::<Option<_>>()?,
        };
        let permission = match object.get("permission") {
            None => PermissionEffect::default(),
            Some(permission) => {
                let permission = permission.as_object()?;
                PermissionEffect {
                    behavior: permission.get("behavior")?.as_str()?.to_owned(),
                    reason: text(permission.get("reason"))?,
                    interrupt: permission.get("interrupt").map_or(Some(false), Value::as_bool)?,
                }
            }
        };
        Some(Self {
            event,
            continue_processing: flag("continue_processing", true)?,
            stop_reason: text(object.get("stop_reason"))?,
            user_notices: strings("user_notices")?,
            terminal_sequences: strings("terminal_sequences")?,
            diagnostics,
            context: strings("context")?,
            feedback: strings("feedback")?,
            permission,
            updated_command: text(object.get("updated_command"))?,
            continue_loop: flag("continue_loop", false)?,
            suppress_original_prompt: flag("suppress_original_prompt", false)?,
        })
    }

    /// Python's `model_dump(mode="json")` of the event's decision model.
    pub fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("continue_processing".into(), self.continue_processing.into());
        object.insert("stop_reason".into(), json!(self.stop_reason));
        object.insert("user_notices".into(), json!(self.user_notices));
        object.insert("terminal_sequences".into(), json!(self.terminal_sequences));
        object.insert(
            "diagnostics".into(),
            Value::Array(self.diagnostics.iter().map(HookDiagnostic::to_json).collect()),
        );
        object.insert("event".into(), self.event.as_str().into());
        let context = || json!(self.context);
        let feedback = || json!(self.feedback);
        match self.event {
            HookEvent::SessionStart | HookEvent::SubagentStart | HookEvent::SubagentStop => {
                object.insert("context".into(), context());
            }
            HookEvent::UserPromptSubmit => {
                object.insert("context".into(), context());
                object.insert(
                    "suppress_original_prompt".into(),
                    self.suppress_original_prompt.into(),
                );
            }
            HookEvent::PermissionRequest => {
                object.insert("permission".into(), self.permission.to_json());
            }
            HookEvent::PreToolUse => {
                object.insert("permission".into(), self.permission.to_json());
                object.insert("updated_command".into(), json!(self.updated_command));
                object.insert("context".into(), context());
            }
            HookEvent::PostToolUse | HookEvent::PostToolUseFailure => {
                object.insert("feedback".into(), feedback());
                object.insert("context".into(), context());
            }
            HookEvent::Stop => {
                object.insert("continue_loop".into(), self.continue_loop.into());
                object.insert("feedback".into(), feedback());
            }
            HookEvent::SessionEnd | HookEvent::Notification | HookEvent::PreCompact => {}
        }
        Value::Object(object)
    }
}
