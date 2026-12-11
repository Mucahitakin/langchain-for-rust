//! Runtime approval-mode switching: Python's `approval_mode.py` (the Store
//! record) and the mode resolution of `agent.py` (`_approval_mode_source`,
//! `_resolve_approval_mode`, `_should_interrupt_tool_call`).
//!
//! Python switches between Manual, Auto, and YOLO per run, never by
//! rebuilding the agent: the run context carries `approval_mode`,
//! `approval_mode_key`, and `thread_id`, and the live mode is the Store item
//! `("deepagents_code", "approval_mode")` / `approval_mode_key(thread_id)`
//! with the value `{"mode": "manual" | "auto" | "yolo"}`. A typed `auto` or
//! `yolo` without a trusted key fails closed to Manual.

use std::any::Any;
use std::sync::Arc;

use langchain::agents::AgentState;
use langchain::agents::middleware::ToolRequest;
use langgraph::{Context, Store};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

pub use crate::hooks::models::ApprovalMode;

/// Store namespace of the per-thread approval-mode records, Python's
/// `APPROVAL_MODE_NAMESPACE`.
pub const APPROVAL_MODE_NAMESPACE: [&str; 2] = ["deepagents_code", "approval_mode"];

/// Python's `coerce_approval_mode`: a validated mode, failing closed to
/// `manual` for anything but the three strings.
pub fn coerce_approval_mode(value: Option<&Value>) -> ApprovalMode {
    match value.and_then(Value::as_str) {
        Some("auto") => ApprovalMode::Auto,
        Some("yolo") => ApprovalMode::Yolo,
        _ => ApprovalMode::Manual,
    }
}

/// The mode a string names exactly, Python's `ApprovalMode(value)`.
pub fn parse_approval_mode(value: &str) -> Option<ApprovalMode> {
    match value {
        "manual" => Some(ApprovalMode::Manual),
        "auto" => Some(ApprovalMode::Auto),
        "yolo" => Some(ApprovalMode::Yolo),
        _ => None,
    }
}

/// Python's `approval_mode_key`: the SHA-256 hex digest of the thread id,
/// so the Store key does not expose the raw id.
pub fn approval_mode_key(thread_id: &str) -> String {
    crate::mcp::trust::hex(&Sha256::digest(thread_id.as_bytes()))
}

/// Python's `approval_mode_payload(mode=...)`: `{"mode": "<value>"}`.
pub fn approval_mode_payload(mode: ApprovalMode) -> Value {
    json!({"mode": mode.as_str()})
}

/// Python's `approval_mode_payload(auto_approve=...)`: `true` is `yolo`.
pub fn approval_mode_payload_from_auto_approve(auto_approve: bool) -> Value {
    approval_mode_payload(if auto_approve { ApprovalMode::Yolo } else { ApprovalMode::Manual })
}

fn namespace() -> Vec<String> {
    APPROVAL_MODE_NAMESPACE.iter().map(|part| (*part).to_owned()).collect()
}

/// Python's `_approval_mode_from_item`: the mode of a Store value, `None`
/// when it is missing or malformed.
pub fn approval_mode_from_value(value: Option<&Value>) -> Option<ApprovalMode> {
    let Some(value) = value else {
        tracing::debug!("Approval-mode store item is missing");
        return None;
    };
    let mode = value.get("mode").and_then(Value::as_str).and_then(parse_approval_mode);
    if mode.is_none() {
        tracing::warn!("Approval-mode store item has invalid contents");
    }
    mode
}

/// Python's `aread_approval_mode_from_store`: the live mode, or `None` when
/// the record cannot be trusted (callers must read `None` as Manual).
pub async fn read_approval_mode_from_store(
    store: Option<&Arc<dyn Store>>,
    key: Option<&str>,
) -> Option<ApprovalMode> {
    let Some(store) = store else {
        tracing::debug!("Approval-mode store is unavailable");
        return None;
    };
    let Some(key) = key.filter(|key| !key.is_empty()) else {
        tracing::debug!("Approval-mode store key is missing or invalid");
        return None;
    };
    match store.get(&namespace(), key).await {
        Ok(item) => approval_mode_from_value(item.as_ref().map(|item| &item.value)),
        Err(error) => {
            tracing::warn!("Could not read approval-mode store item: {error}");
            None
        }
    }
}

/// Python's `awrite_approval_mode`: writes the thread's live mode to the
/// Store the agent reads and returns the key written. This is how a client
/// switches Manual / Auto / YOLO for a thread between (or during) runs.
///
/// # Errors
///
/// The Store's error.
pub async fn write_approval_mode(
    store: &dyn Store,
    thread_id: &str,
    mode: ApprovalMode,
) -> langchain_core::Result<String> {
    let key = approval_mode_key(thread_id);
    store.put(&namespace(), &key, approval_mode_payload(mode)).await?;
    Ok(key)
}

/// The run context of the CLI agent, Python's `CLIContextSchema`: pass it
/// with [`RunConfig::with_context`](langgraph::RunConfig::with_context).
/// A `serde_json::Value` object with the same keys is accepted too, as
/// Python accepts the plain dict a `RemoteGraph` sends.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CliContext {
    /// Model override for the run.
    pub model: Option<String>,
    /// Model parameters for the run.
    pub model_params: Map<String, Value>,
    /// Summarization model for the run.
    pub summarization_model: Option<String>,
    /// Profile overrides for the run.
    pub profile_overrides: Map<String, Value>,
    /// Context limit override.
    pub model_context_limit: Option<i64>,
    /// Auto classifier model for the run (`/auto model`);
    /// [`INHERIT_CLASSIFIER_MODEL`](crate::auto_mode::INHERIT_CLASSIFIER_MODEL)
    /// selects the main model.
    pub classifier_model: Option<String>,
    /// The mode the client believes is active: `manual`, `auto`, or `yolo`.
    /// `auto` and `yolo` take effect only with a trusted
    /// [`approval_mode_key`](Self::approval_mode_key).
    pub approval_mode: String,
    /// Legacy Boolean auto-approve (`true` is YOLO without a Store record).
    pub auto_approve: bool,
    /// The Store key of the live mode, [`approval_mode_key`] of the thread.
    pub approval_mode_key: Option<String>,
    /// The thread the key belongs to.
    pub thread_id: Option<String>,
    /// The user turn, the `turn_id` of the prompt metadata.
    pub turn_id: Option<String>,
    /// Hooks snapshot id.
    pub hooks_snapshot_id: Option<String>,
    /// Server-side hook events enabled for the run.
    pub hooks_server_events: Vec<String>,
    /// Prompt id.
    pub prompt_id: Option<String>,
    /// The bound workspace, with its `cwd`.
    pub workspace: Map<String, Value>,
}

impl CliContext {
    /// The context of a run in `mode` on `thread_id`, Python's
    /// `CLIContext(approval_mode=..., approval_mode_key=..., thread_id=...)`.
    /// Write the same mode to the Store with [`write_approval_mode`].
    pub fn for_thread(thread_id: &str, mode: ApprovalMode) -> Self {
        Self {
            approval_mode: mode.as_str().to_owned(),
            approval_mode_key: Some(approval_mode_key(thread_id)),
            thread_id: Some(thread_id.to_owned()),
            ..Self::default()
        }
    }

    /// Python's `CLIContextSchema.from_payload`: the typed context, or a
    /// JSON object read field by field.
    pub fn from_payload(payload: &(dyn Any + Send + Sync)) -> Option<Self> {
        if let Some(context) = payload.downcast_ref::<Self>() {
            return Some(context.clone());
        }
        let value = payload.downcast_ref::<Value>()?;
        serde_json::from_value(value.clone()).ok()
    }
}

/// The run context as Python's approval code reads it: either the typed
/// schema (every field present) or a dict (only the keys it has).
#[derive(Debug, Clone, Default)]
pub struct ContextView {
    /// Whether there was a context at all.
    pub present: bool,
    /// Whether the context was of a type Python does not accept.
    pub unexpected_type: Option<&'static str>,
    /// Whether `approval_mode` was present (always for the typed schema).
    pub has_typed_mode: bool,
    /// The raw fields.
    pub fields: Map<String, Value>,
}

impl ContextView {
    /// Reads the run context of `context`.
    pub fn of(context: &Context) -> Self {
        match context.context_any() {
            Some(payload) => Self::from_any(payload.as_ref()),
            None => Self::default(),
        }
    }

    /// Reads a context payload.
    pub fn from_any(payload: &(dyn Any + Send + Sync)) -> Self {
        if let Some(typed) = payload.downcast_ref::<CliContext>() {
            let fields = match serde_json::to_value(typed) {
                Ok(Value::Object(fields)) => fields,
                _ => Map::new(),
            };
            return Self { present: true, unexpected_type: None, has_typed_mode: true, fields };
        }
        if let Some(Value::Object(fields)) = payload.downcast_ref::<Value>() {
            return Self {
                present: true,
                unexpected_type: None,
                has_typed_mode: fields.contains_key("approval_mode"),
                fields: fields.clone(),
            };
        }
        let name = if payload.downcast_ref::<Value>().is_some() { "json value" } else { "unknown" };
        Self {
            present: true,
            unexpected_type: Some(name),
            has_typed_mode: false,
            fields: Map::new(),
        }
    }

    /// Python's `_context_value`: a field, `None` when absent or null.
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.fields.get(name).filter(|value| !value.is_null())
    }

    /// A string field.
    pub fn str(&self, name: &str) -> Option<&str> {
        self.get(name).and_then(Value::as_str)
    }
}

/// Where the live mode comes from, Python's `_DecidedMode | _LiveLookup`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalSource {
    /// Decided from the context alone: only Manual or YOLO.
    Decided(ApprovalMode),
    /// A trusted Store key whose record must be read, failing closed to
    /// Manual.
    Live(String),
}

/// Python's `_validated_live_approval_key`.
pub fn validated_live_approval_key(key: Option<&str>, thread_id: Option<&Value>) -> Option<String> {
    let key = key.filter(|key| !key.is_empty())?;
    let Some(thread_id) = thread_id.and_then(Value::as_str).filter(|id| !id.is_empty()) else {
        return Some(key.to_owned());
    };
    if key == approval_mode_key(thread_id) {
        return Some(key.to_owned());
    }
    tracing::warn!("Approval-mode Store key does not match the active thread");
    None
}

/// Python's `_approval_mode_source`.
pub fn approval_mode_source(context: &ContextView) -> ApprovalSource {
    if !context.present {
        return ApprovalSource::Decided(ApprovalMode::Manual);
    }
    if let Some(kind) = context.unexpected_type {
        tracing::warn!(
            "approval predicate received unexpected context type {kind}; interrupting for safety"
        );
        return ApprovalSource::Decided(ApprovalMode::Manual);
    }
    if let Some(raw_key) = context.get("approval_mode_key") {
        let Some(raw_key) = raw_key.as_str().filter(|key| !key.is_empty()) else {
            tracing::warn!("Approval-mode Store key is malformed");
            return ApprovalSource::Decided(ApprovalMode::Manual);
        };
        return match validated_live_approval_key(Some(raw_key), context.get("thread_id")) {
            Some(key) => ApprovalSource::Live(key),
            None => ApprovalSource::Decided(ApprovalMode::Manual),
        };
    }
    let legacy_auto = context.get("auto_approve") == Some(&Value::Bool(true));
    if context.has_typed_mode {
        let raw_mode = context.get("approval_mode");
        let requested = coerce_approval_mode(raw_mode);
        if requested != ApprovalMode::Manual {
            tracing::warn!("Typed autonomous mode is missing its Store key; using Manual");
        } else if raw_mode.and_then(Value::as_str) == Some("manual") && legacy_auto {
            return ApprovalSource::Decided(ApprovalMode::Yolo);
        }
        return ApprovalSource::Decided(ApprovalMode::Manual);
    }
    if legacy_auto {
        return ApprovalSource::Decided(ApprovalMode::Yolo);
    }
    ApprovalSource::Decided(ApprovalMode::Manual)
}

/// Python's `_aresolve_approval_mode`: the live mode of the run, failing
/// closed to Manual.
pub async fn resolve_approval_mode(context: &Context) -> ApprovalMode {
    match approval_mode_source(&ContextView::of(context)) {
        ApprovalSource::Decided(mode) => mode,
        ApprovalSource::Live(key) => {
            match read_approval_mode_from_store(context.store(), Some(&key)).await {
                Some(mode) => mode,
                None => {
                    tracing::warn!(
                        "Approval-mode store item is unavailable; interrupting for safety"
                    );
                    ApprovalMode::Manual
                }
            }
        }
    }
}

/// Python's `_resolve_approval_mode` through a synchronous Store: the Rust
/// Store is asynchronous, so a live record cannot be read here and fails
/// closed to Manual, as the server's async Store rejects Python's
/// synchronous read. The middleware of this module resolve the live record
/// asynchronously before routing; this is only for callers outside them.
pub fn resolve_approval_mode_sync(context: &Context) -> ApprovalMode {
    match approval_mode_source(&ContextView::of(context)) {
        ApprovalSource::Decided(mode) => mode,
        ApprovalSource::Live(_) => {
            tracing::warn!("Approval-mode store item is unavailable; interrupting for safety");
            ApprovalMode::Manual
        }
    }
}

/// Python's `hook_permission_behavior`: the explicit `allow` / `deny` of a
/// `PreToolUse` hook for a call, recorded by the hooks middleware.
pub fn hook_permission_behavior(state: &AgentState, tool_call_id: &str) -> Option<&'static str> {
    let outcome =
        state.data.get(crate::hooks::middleware::PRE_TOOL_STATE_KEY)?.get(tool_call_id)?;
    match outcome.as_object()?.get("behavior")?.as_str()? {
        "allow" => Some("allow"),
        "deny" => Some("deny"),
        _ => None,
    }
}

/// Python's `hook_decided_permission`.
pub fn hook_decided_permission(state: &AgentState, tool_call_id: &str) -> bool {
    hook_permission_behavior(state, tool_call_id).is_some()
}

/// Python's `hook_explicitly_allowed`.
pub fn hook_explicitly_allowed(state: &AgentState, tool_call_id: &str) -> bool {
    state
        .data
        .get(crate::hooks::middleware::PRE_TOOL_STATE_KEY)
        .and_then(|outcomes| outcomes.get(tool_call_id))
        .and_then(|outcome| outcome.get("hook_allowed"))
        == Some(&Value::Bool(true))
}

/// The routing decision of Python's `_should_interrupt_tool_call` once the
/// mode is known: YOLO never interrupts, Auto interrupts only where Auto is
/// not eligible, Manual always.
pub fn should_interrupt_in_mode(mode: ApprovalMode, auto_mode_enabled: bool) -> bool {
    match mode {
        ApprovalMode::Yolo => false,
        ApprovalMode::Auto => !auto_mode_enabled,
        ApprovalMode::Manual => true,
    }
}

/// Python's `_should_interrupt_tool_call` with a mode the async hook
/// already resolved (Python's `_RoutingDecision`), or `None` to resolve it
/// synchronously.
pub fn should_interrupt_tool_call_with(
    request: &ToolRequest,
    routed: Option<ApprovalMode>,
    auto_mode_enabled: bool,
) -> bool {
    if hook_decided_permission(&request.state, &request.call.id) {
        return false;
    }
    let mode = routed.unwrap_or_else(|| resolve_approval_mode_sync(&request.context));
    should_interrupt_in_mode(mode, auto_mode_enabled)
}

/// Python's `_should_interrupt_tool_call` (the stock-HITL `when`
/// predicate).
pub fn should_interrupt_tool_call(request: &ToolRequest, auto_mode_enabled: bool) -> bool {
    should_interrupt_tool_call_with(request, None, auto_mode_enabled)
}
