//! The compatible JSON wire contract, Python's
//! `deepagents_code.hooks.models.wire` and `deepagents_code.hooks.projection`.

use std::path::Path;

use serde_json::{Map, Value};

use super::models::{AgentIdentity, DomainEvent, HookInvocation};
use super::tools::to_wire_call;

/// The stdin payload of a command handler, Python's `project_hook_input`
/// dumped with `by_alias=True, exclude_none=True`: fields in Python's
/// declaration order.
///
/// # Errors
///
/// `SubagentStop` without an agent transcript path, as in Python.
pub fn project_hook_input(
    invocation: &HookInvocation,
    transcript_path: &Path,
    agent_transcript_path: Option<&Path>,
) -> Result<Map<String, Value>, String> {
    let context = &invocation.context;
    let event = &invocation.event;
    let mut out = Map::new();
    out.insert("session_id".into(), context.thread_id.clone().into());
    out.insert("transcript_path".into(), path_text(transcript_path).into());
    out.insert("cwd".into(), path_text(&context.cwd).into());
    out.insert("hook_event_name".into(), event.event().as_str().into());
    if let Some(prompt_id) = &context.prompt_id {
        out.insert("prompt_id".into(), prompt_id.clone().into());
    }
    out.insert("permission_mode".into(), context.approval_mode.wire().into());
    if let Some(effort) = &context.effort {
        let mut level = Map::new();
        level.insert("level".into(), effort.clone().into());
        out.insert("effort".into(), Value::Object(level));
    }
    let identity: Option<&AgentIdentity> = match event {
        DomainEvent::SubagentStart { agent } | DomainEvent::SubagentStop { agent, .. } => {
            Some(agent)
        }
        _ => context.agent.as_ref(),
    };
    if let Some(identity) = identity {
        out.insert("agent_id".into(), identity.id.clone().into());
        out.insert("agent_type".into(), identity.name.clone().into());
    }
    match event {
        DomainEvent::SessionStart { cause, model } => {
            out.insert("source".into(), cause.as_str().into());
            if let Some(model) = model {
                out.insert("model".into(), model.clone().into());
            }
        }
        DomainEvent::UserPromptSubmit { prompt } => {
            out.insert("prompt".into(), prompt.clone().into());
        }
        DomainEvent::SessionEnd { cause } => {
            out.insert("reason".into(), cause.as_str().into());
        }
        DomainEvent::PermissionRequest { call } => {
            let (name, input) = to_wire_call(call);
            out.insert("tool_name".into(), name.into());
            out.insert("tool_input".into(), Value::Object(input));
            out.insert("permission_suggestions".into(), Value::Array(Vec::new()));
        }
        DomainEvent::Notification { kind, message, title } => {
            out.insert("message".into(), message.clone().into());
            out.insert("notification_type".into(), kind.wire().into());
            if let Some(title) = title {
                out.insert("title".into(), title.clone().into());
            }
        }
        DomainEvent::PreToolUse { call } => {
            let (name, input) = to_wire_call(call);
            out.insert("tool_name".into(), name.into());
            out.insert("tool_input".into(), Value::Object(input));
            out.insert("tool_use_id".into(), call.id.clone().into());
        }
        DomainEvent::PostToolUse { call, result, duration_ms } => {
            let (name, input) = to_wire_call(call);
            out.insert("tool_name".into(), name.into());
            out.insert("tool_input".into(), Value::Object(input));
            if !result.is_null() {
                out.insert("tool_response".into(), result.clone());
            }
            out.insert("tool_use_id".into(), call.id.clone().into());
            if let Some(duration) = duration_ms {
                out.insert("duration_ms".into(), (*duration).into());
            }
        }
        DomainEvent::PostToolUseFailure { call, error, is_interrupt, duration_ms } => {
            let (name, input) = to_wire_call(call);
            out.insert("tool_name".into(), name.into());
            out.insert("tool_input".into(), Value::Object(input));
            out.insert("tool_use_id".into(), call.id.clone().into());
            out.insert("error".into(), error.clone().into());
            out.insert("is_interrupt".into(), (*is_interrupt).into());
            if let Some(duration) = duration_ms {
                out.insert("duration_ms".into(), (*duration).into());
            }
        }
        DomainEvent::PreCompact { trigger, custom_instructions } => {
            out.insert("trigger".into(), trigger.as_str().into());
            out.insert("custom_instructions".into(), custom_instructions.clone().into());
        }
        DomainEvent::Stop { continuation_count, last_assistant_message } => {
            out.insert("stop_hook_active".into(), (*continuation_count > 0).into());
            out.insert("last_assistant_message".into(), last_assistant_message.clone().into());
            out.insert("background_tasks".into(), Value::Array(Vec::new()));
            out.insert("session_crons".into(), Value::Array(Vec::new()));
        }
        DomainEvent::SubagentStart { .. } => {}
        DomainEvent::SubagentStop { continuation_count, last_assistant_message, .. } => {
            let Some(agent_path) = agent_transcript_path else {
                return Err("SubagentStop requires a materialized agent transcript path".into());
            };
            out.insert("stop_hook_active".into(), (*continuation_count > 0).into());
            out.insert("agent_transcript_path".into(), path_text(agent_path).into());
            out.insert("last_assistant_message".into(), last_assistant_message.clone().into());
            out.insert("background_tasks".into(), Value::Array(Vec::new()));
            out.insert("session_crons".into(), Value::Array(Vec::new()));
        }
    }
    Ok(out)
}

/// Python's `str(path)`.
pub(crate) fn path_text(path: &Path) -> String {
    path.display().to_string()
}

/// Compact JSON bytes for command stdin, Python's `serialize_hook_input`
/// (pydantic's `dump_json`: no spaces, non-ASCII as UTF-8).
///
/// # Errors
///
/// See [`project_hook_input`].
pub fn serialize_hook_input(
    invocation: &HookInvocation,
    transcript_path: &Path,
    agent_transcript_path: Option<&Path>,
) -> Result<Vec<u8>, String> {
    let payload = project_hook_input(invocation, transcript_path, agent_transcript_path)?;
    serde_json::to_vec(&Value::Object(payload)).map_err(|e| e.to_string())
}

/// Event-specific hook output, Python's `HookSpecificOutput` union.
#[derive(Debug, Clone, PartialEq)]
pub enum SpecificOutput {
    /// `SessionStart`.
    SessionStart {
        /// `additionalContext`.
        additional_context: Option<String>,
        /// `initialUserMessage`.
        initial_user_message: Option<String>,
        /// `sessionTitle`.
        session_title: Option<String>,
        /// `watchPaths`.
        watch_paths: Vec<String>,
        /// `reloadSkills`.
        reload_skills: bool,
    },
    /// `UserPromptSubmit`.
    UserPromptSubmit {
        /// `additionalContext`.
        additional_context: Option<String>,
        /// `sessionTitle`.
        session_title: Option<String>,
        /// `suppressOriginalPrompt`.
        suppress_original_prompt: bool,
    },
    /// `PreToolUse`.
    PreToolUse {
        /// `permissionDecision`.
        permission_decision: Option<String>,
        /// `permissionDecisionReason`.
        permission_decision_reason: Option<String>,
        /// `updatedInput`.
        updated_input: Option<Map<String, Value>>,
        /// `additionalContext`.
        additional_context: Option<String>,
    },
    /// `PermissionRequest`.
    PermissionRequest {
        /// `decision.behavior`: `allow` or `deny`.
        behavior: String,
        /// `decision.updatedInput` (allow).
        updated_input: Option<Map<String, Value>>,
        /// Whether `decision.updatedPermissions` is non-empty (allow).
        has_updated_permissions: bool,
        /// `decision.message` (deny).
        message: Option<String>,
        /// `decision.interrupt` (deny).
        interrupt: bool,
    },
    /// `PostToolUse`.
    PostToolUse {
        /// `additionalContext`.
        additional_context: Option<String>,
        /// `updatedToolOutput` is not null.
        has_updated_tool_output: bool,
        /// `updatedMCPToolOutput` is not null.
        has_updated_mcp_tool_output: bool,
    },
    /// `PostToolUseFailure`, `Stop`, `SubagentStart`, `SubagentStop`.
    Context {
        /// The event name.
        event: String,
        /// `additionalContext`.
        additional_context: Option<String>,
    },
}

impl SpecificOutput {
    /// `hookEventName`.
    pub fn event_name(&self) -> &str {
        match self {
            Self::SessionStart { .. } => "SessionStart",
            Self::UserPromptSubmit { .. } => "UserPromptSubmit",
            Self::PreToolUse { .. } => "PreToolUse",
            Self::PermissionRequest { .. } => "PermissionRequest",
            Self::PostToolUse { .. } => "PostToolUse",
            Self::Context { event, .. } => event,
        }
    }
}

/// Validated hook output, Python's `HookWireOutput`.
#[derive(Debug, Clone, PartialEq)]
pub struct WireOutput {
    /// `continue`.
    pub continue_: bool,
    /// `stopReason`.
    pub stop_reason: Option<String>,
    /// `suppressOutput`.
    pub suppress_output: bool,
    /// `systemMessage`.
    pub system_message: Option<String>,
    /// `terminalSequence`.
    pub terminal_sequence: Option<String>,
    /// `decision == "block"`.
    pub block: bool,
    /// `reason`.
    pub reason: Option<String>,
    /// `hookSpecificOutput`.
    pub specific: Option<SpecificOutput>,
    /// Unknown top-level keys, kept as pydantic's `extra="allow"` does.
    pub extras: Vec<String>,
}

impl WireOutput {
    /// The synthetic output of exit status 2: `decision: "block"`.
    pub fn block(reason: impl Into<String>) -> Self {
        Self {
            continue_: true,
            stop_reason: None,
            suppress_output: false,
            system_message: None,
            terminal_sequence: None,
            block: true,
            reason: Some(reason.into()),
            specific: None,
            extras: Vec::new(),
        }
    }
}

type Check<T> = Result<T, ()>;

/// Pydantic's lax `bool` from a Python value.
fn lax_bool(value: &Value) -> Check<bool> {
    match value {
        Value::Bool(b) => Ok(*b),
        Value::Number(n) => match n.as_f64() {
            Some(0.0) => Ok(false),
            Some(1.0) => Ok(true),
            _ => Err(()),
        },
        Value::String(text) => match text.to_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Ok(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Ok(true),
            _ => Err(()),
        },
        _ => Err(()),
    }
}

fn opt_bool(object: &Map<String, Value>, key: &str, default: bool) -> Check<bool> {
    object.get(key).map_or(Ok(default), lax_bool)
}

fn opt_str(object: &Map<String, Value>, key: &str) -> Check<Option<String>> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(()),
    }
}

fn opt_object(object: &Map<String, Value>, key: &str) -> Check<Option<Map<String, Value>>> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(map)) => Ok(Some(map.clone())),
        Some(_) => Err(()),
    }
}

fn str_list(object: &Map<String, Value>, key: &str) -> Check<Vec<String>> {
    match object.get(key) {
        None => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            items.iter().map(|item| item.as_str().map(str::to_owned).ok_or(())).collect()
        }
        Some(_) => Err(()),
    }
}

fn literal(value: &Value, allowed: &[&str]) -> Check<String> {
    value.as_str().filter(|text| allowed.contains(text)).map(str::to_owned).ok_or(())
}

const DESTINATIONS: &[&str] = &["session", "localSettings", "projectSettings", "userSettings"];
const BEHAVIORS: &[&str] = &["allow", "deny", "ask"];
const MODES: &[&str] =
    &["default", "plan", "acceptEdits", "auto", "dontAsk", "bypassPermissions", "manual"];

/// Python's `PermissionUpdate` discriminated union.
fn permission_update(value: &Value) -> Check<()> {
    let object = value.as_object().ok_or(())?;
    let kind = object.get("type").ok_or(())?;
    let kind = literal(
        kind,
        &[
            "addRules",
            "replaceRules",
            "removeRules",
            "setMode",
            "addDirectories",
            "removeDirectories",
        ],
    )?;
    let destination = object.get("destination").ok_or(())?;
    literal(destination, DESTINATIONS)?;
    match kind.as_str() {
        "setMode" => {
            literal(object.get("mode").ok_or(())?, MODES)?;
        }
        "addDirectories" | "removeDirectories" => {
            let Some(Value::Array(items)) = object.get("directories") else { return Err(()) };
            if !items.iter().all(Value::is_string) {
                return Err(());
            }
        }
        _ => {
            literal(object.get("behavior").ok_or(())?, BEHAVIORS)?;
            let Some(Value::Array(rules)) = object.get("rules") else { return Err(()) };
            for rule in rules {
                let rule = rule.as_object().ok_or(())?;
                rule.get("toolName").and_then(Value::as_str).ok_or(())?;
                opt_str(rule, "ruleContent")?;
            }
        }
    }
    Ok(())
}

fn specific_output(value: &Value) -> Check<SpecificOutput> {
    let object = value.as_object().ok_or(())?;
    let tag = object.get("hookEventName").and_then(Value::as_str).ok_or(())?;
    let context = opt_str(object, "additionalContext")?;
    Ok(match tag {
        "SessionStart" => SpecificOutput::SessionStart {
            additional_context: context,
            initial_user_message: opt_str(object, "initialUserMessage")?,
            session_title: opt_str(object, "sessionTitle")?,
            watch_paths: str_list(object, "watchPaths")?,
            reload_skills: opt_bool(object, "reloadSkills", false)?,
        },
        "UserPromptSubmit" => SpecificOutput::UserPromptSubmit {
            additional_context: context,
            session_title: opt_str(object, "sessionTitle")?,
            suppress_original_prompt: opt_bool(object, "suppressOriginalPrompt", false)?,
        },
        "PreToolUse" => SpecificOutput::PreToolUse {
            permission_decision: match object.get("permissionDecision") {
                None | Some(Value::Null) => None,
                Some(value) => Some(literal(value, &["allow", "deny", "ask", "defer"])?),
            },
            permission_decision_reason: opt_str(object, "permissionDecisionReason")?,
            updated_input: opt_object(object, "updatedInput")?,
            additional_context: context,
        },
        "PermissionRequest" => {
            let decision = object.get("decision").and_then(Value::as_object).ok_or(())?;
            let behavior = literal(decision.get("behavior").ok_or(())?, &["allow", "deny"])?;
            if behavior == "allow" {
                let updates = match decision.get("updatedPermissions") {
                    None => Vec::new(),
                    Some(Value::Array(items)) => items.clone(),
                    Some(_) => return Err(()),
                };
                for update in &updates {
                    permission_update(update)?;
                }
                SpecificOutput::PermissionRequest {
                    behavior,
                    updated_input: opt_object(decision, "updatedInput")?,
                    has_updated_permissions: !updates.is_empty(),
                    message: None,
                    interrupt: false,
                }
            } else {
                SpecificOutput::PermissionRequest {
                    behavior,
                    updated_input: None,
                    has_updated_permissions: false,
                    message: opt_str(decision, "message")?,
                    interrupt: opt_bool(decision, "interrupt", false)?,
                }
            }
        }
        "PostToolUse" => SpecificOutput::PostToolUse {
            additional_context: context,
            has_updated_tool_output: object
                .get("updatedToolOutput")
                .is_some_and(|value| !value.is_null()),
            has_updated_mcp_tool_output: object
                .get("updatedMCPToolOutput")
                .is_some_and(|value| !value.is_null()),
        },
        "PostToolUseFailure" | "Stop" | "SubagentStart" | "SubagentStop" => {
            SpecificOutput::Context { event: tag.to_owned(), additional_context: context }
        }
        _ => return Err(()),
    })
}

const KNOWN_OUTPUT_FIELDS: &[&str] = &[
    "continue",
    "stopReason",
    "suppressOutput",
    "systemMessage",
    "terminalSequence",
    "decision",
    "reason",
    "hookSpecificOutput",
];

/// Validates decoded handler stdout, Python's
/// `HOOK_WIRE_OUTPUT_ADAPTER.validate_python` (pydantic's lax mode).
///
/// # Errors
///
/// When the output does not follow the protocol.
pub fn validate_wire_output(value: &Value) -> Result<WireOutput, InvalidWireOutput> {
    validate(value).map_err(|()| InvalidWireOutput)
}

/// Output that does not follow the protocol (pydantic's `ValidationError`
/// titled `HookWireOutput`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidWireOutput;

fn validate(value: &Value) -> Check<WireOutput> {
    let object = value.as_object().ok_or(())?;
    let decision = match object.get("decision") {
        None | Some(Value::Null) => false,
        Some(value) => {
            literal(value, &["block"])?;
            true
        }
    };
    let specific = match object.get("hookSpecificOutput") {
        None | Some(Value::Null) => None,
        Some(value) => Some(specific_output(value)?),
    };
    Ok(WireOutput {
        continue_: opt_bool(object, "continue", true)?,
        stop_reason: opt_str(object, "stopReason")?,
        suppress_output: opt_bool(object, "suppressOutput", false)?,
        system_message: opt_str(object, "systemMessage")?,
        terminal_sequence: opt_str(object, "terminalSequence")?,
        block: decision,
        reason: opt_str(object, "reason")?,
        specific,
        extras: object
            .keys()
            .filter(|key| !KNOWN_OUTPUT_FIELDS.contains(&key.as_str()))
            .cloned()
            .collect(),
    })
}
