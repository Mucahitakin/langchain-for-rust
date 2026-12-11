//! The checkpointed and Store-backed records of Python's
//! `AutoModeHITLMiddleware` (`auto_mode.py`): the denial counters, the
//! bounded classifier conversation, the decision plan, and the provenance
//! of the managed scratch files, with their validators and reducers.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use langgraph::Store;
use serde_json::{Map, Value, json};

use crate::approvals::mode::{ApprovalMode, parse_approval_mode};

/// Store namespace of the counters, Python's `AUTO_MODE_COUNTERS_NAMESPACE`.
pub const AUTO_MODE_COUNTERS_NAMESPACE: [&str; 2] = ["deepagents_code", "auto_mode_counters"];
/// Python's `AUTO_CLASSIFIER_CONVERSATION_STATE_KEY`.
pub const AUTO_CLASSIFIER_CONVERSATION_STATE_KEY: &str = "_auto_classifier_conversation";
/// The private plan channel, Python's `_auto_decision_plan`.
pub const AUTO_DECISION_PLAN_STATE_KEY: &str = "_auto_decision_plan";
/// Python's `_TEMP_ARTIFACT_STATE_KEY`.
pub const TEMP_ARTIFACT_STATE_KEY: &str = "_auto_temp_artifacts";
/// Python's `_TEMP_ARTIFACT_PREFIX`.
pub const TEMP_ARTIFACT_PREFIX: &str = "dcode-scratch-";
/// Python's `_MAX_CLASSIFIER_CONVERSATION_TURNS`.
pub const MAX_CLASSIFIER_CONVERSATION_TURNS: usize = 8;
/// Python's `_TOTAL_DENIAL_FALLBACK`.
pub const TOTAL_DENIAL_FALLBACK: u64 = 20;
/// Python's `_CONSECUTIVE_DENIAL_FALLBACK`.
pub const CONSECUTIVE_DENIAL_FALLBACK: u64 = 3;
/// Python's `_CONSECUTIVE_UNAVAILABLE_FALLBACK`.
pub const CONSECUTIVE_UNAVAILABLE_FALLBACK: u64 = 2;
/// Python's `_FALLBACK_REASON_CODES`: internal codes, as opposed to prose.
pub const FALLBACK_REASON_CODES: [&str; 6] = [
    "approval_mode_unavailable",
    "control_state_unavailable",
    "consecutive_policy_denials",
    "classifier_unavailable",
    "repeated_batch",
    "total_policy_denials",
];
/// Python's `AutoDecisionCategory` values.
pub const AUTO_DECISION_CATEGORIES: [&str; 9] = [
    "scope_escalation",
    "destructive_action",
    "credential_access",
    "external_sharing",
    "security_bypass",
    "persistence",
    "protected_resource",
    "trust_boundary",
    "other_policy",
];
/// Python's `DecisionDisposition` values.
pub const DISPOSITIONS: [&str; 5] = [
    "deterministic_allow",
    "classifier_allow",
    "policy_deny",
    "classifier_unavailable",
    "require_human",
];

/// Python's `AutoModeCounters`: server-owned denial and availability
/// counters of one thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoModeCounters {
    /// `consecutive_denials`.
    pub consecutive_denials: u64,
    /// `total_denials`.
    pub total_denials: u64,
    /// `consecutive_unavailable`.
    pub consecutive_unavailable: u64,
    /// `last_batch_id`.
    pub last_batch_id: Option<String>,
    /// `last_turn_id`.
    pub last_turn_id: Option<String>,
    /// `last_mode`.
    pub last_mode: String,
    /// `classifier_config_failed_spec`: the latched spec of a classifier
    /// that could not be built.
    pub classifier_config_failed_spec: Option<String>,
}

impl AutoModeCounters {
    /// Python's `_default_counters`.
    pub fn new(mode: ApprovalMode) -> Self {
        Self {
            consecutive_denials: 0,
            total_denials: 0,
            consecutive_unavailable: 0,
            last_batch_id: None,
            last_turn_id: None,
            last_mode: mode.as_str().to_owned(),
            classifier_config_failed_spec: None,
        }
    }

    /// The Store value, Python's `dict(counters)`.
    pub fn to_value(&self) -> Value {
        json!({
            "consecutive_denials": self.consecutive_denials,
            "total_denials": self.total_denials,
            "consecutive_unavailable": self.consecutive_unavailable,
            "last_batch_id": self.last_batch_id,
            "last_turn_id": self.last_turn_id,
            "last_mode": self.last_mode,
            "classifier_config_failed_spec": self.classifier_config_failed_spec,
        })
    }

    /// Python's `_validate_counters`.
    pub fn validate(value: &Value) -> Option<Self> {
        let map = value.as_object()?;
        let count = |name: &str| map.get(name).and_then(Value::as_u64);
        let consecutive_denials = count("consecutive_denials")?;
        let total_denials = count("total_denials")?;
        let consecutive_unavailable = count("consecutive_unavailable")?;
        let optional = |name: &str| match map.get(name) {
            None | Some(Value::Null) => Some(None),
            Some(Value::String(text)) => Some(Some(text.clone())),
            Some(_) => None,
        };
        let last_batch_id = optional("last_batch_id")?;
        let last_turn_id = optional("last_turn_id")?;
        let last_mode = match map.get("last_mode") {
            None => "manual".to_owned(),
            Some(Value::String(mode)) if parse_approval_mode(mode).is_some() => mode.clone(),
            Some(_) => return None,
        };
        let classifier_config_failed_spec = optional("classifier_config_failed_spec")?;
        Some(Self {
            consecutive_denials,
            total_denials,
            consecutive_unavailable,
            last_batch_id,
            last_turn_id,
            last_mode,
            classifier_config_failed_spec,
        })
    }
}

fn counters_namespace() -> Vec<String> {
    AUTO_MODE_COUNTERS_NAMESPACE.iter().map(|part| (*part).to_owned()).collect()
}

/// Python's `_read_counters`: the counters of a thread, defaults when there
/// are none, `None` when the Store fails or the record is malformed.
pub async fn read_counters(
    store: Option<&Arc<dyn Store>>,
    thread_key: &str,
    mode: ApprovalMode,
) -> Option<AutoModeCounters> {
    let store = store?;
    let item = match store.get(&counters_namespace(), thread_key).await {
        Ok(item) => item,
        Err(error) => {
            tracing::warn!("Could not read Auto mode counters: {error}");
            return None;
        }
    };
    let Some(item) = item else { return Some(AutoModeCounters::new(mode)) };
    let counters = AutoModeCounters::validate(&item.value);
    if counters.is_none() {
        tracing::warn!("Auto mode counter record is malformed");
    }
    counters
}

/// Python's `_write_counters`: whether the write succeeded.
pub async fn write_counters(
    store: Option<&Arc<dyn Store>>,
    thread_key: &str,
    counters: &AutoModeCounters,
) -> bool {
    let Some(store) = store else { return false };
    match store.put(&counters_namespace(), thread_key, counters.to_value()).await {
        Ok(()) => true,
        Err(error) => {
            tracing::warn!("Could not write Auto mode counters: {error}");
            false
        }
    }
}

/// One checkpointed classifier request and its validated response, Python's
/// `AutoClassifierTurn`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifierTurn {
    /// `request`.
    pub request: String,
    /// `response`.
    pub response: String,
}

/// Python's `AutoClassifierConversation`: bounded provider-neutral history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifierConversation {
    /// `identity`.
    pub identity: String,
    /// `turns`.
    pub turns: Vec<ClassifierTurn>,
    /// `revision`.
    pub revision: u64,
}

impl ClassifierConversation {
    /// The state value.
    pub fn to_value(&self) -> Value {
        let turns: Vec<Value> = self
            .turns
            .iter()
            .map(|turn| json!({"request": turn.request, "response": turn.response}))
            .collect();
        json!({"identity": self.identity, "turns": turns, "revision": self.revision})
    }

    /// Python's `_validate_classifier_conversation`.
    pub fn validate(value: &Value) -> Option<Self> {
        let map = value.as_object()?;
        let identity = map.get("identity")?.as_str().filter(|s| !s.is_empty())?;
        let turns = map.get("turns")?.as_array()?;
        let revision = map.get("revision")?.as_u64().filter(|r| *r >= 1)?;
        let start = turns.len().saturating_sub(MAX_CLASSIFIER_CONVERSATION_TURNS);
        let mut validated = Vec::new();
        for turn in &turns[start..] {
            let turn = turn.as_object()?;
            let request = turn.get("request")?.as_str()?;
            let response = turn.get("response")?.as_str()?;
            validated.push(ClassifierTurn { request: request.into(), response: response.into() });
        }
        Some(Self { identity: identity.to_owned(), turns: validated, revision })
    }
}

/// Python's `_merge_classifier_conversation`, the channel's reducer: the
/// valid conversation with the greatest revision.
pub fn merge_classifier_conversation(current: Option<Value>, update: Value) -> Value {
    let current = current.as_ref().and_then(ClassifierConversation::validate);
    let update = ClassifierConversation::validate(&update);
    let merged = match (current, update) {
        (current, None) => current,
        (None, Some(update)) => Some(update),
        (Some(current), Some(update)) => {
            if update.revision >= current.revision {
                Some(update)
            } else {
                Some(current)
            }
        }
    };
    merged.map_or(Value::Null, |conversation| conversation.to_value())
}

/// Python's `AutoTempArtifact`: provenance of one exclusively allocated
/// scratch file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TempArtifact {
    /// `allocation_id`.
    pub allocation_id: String,
    /// `file_path`.
    pub file_path: String,
    /// `thread_key`.
    pub thread_key: String,
    /// `turn_id`.
    pub turn_id: String,
    /// `created_by_tool_call_id`.
    pub created_by_tool_call_id: String,
    /// `file_device`.
    pub file_device: u64,
    /// `file_inode`.
    pub file_inode: u64,
}

impl TempArtifact {
    /// The state value.
    pub fn to_value(&self) -> Value {
        json!({
            "allocation_id": self.allocation_id,
            "file_path": self.file_path,
            "thread_key": self.thread_key,
            "turn_id": self.turn_id,
            "created_by_tool_call_id": self.created_by_tool_call_id,
            "file_device": self.file_device,
            "file_inode": self.file_inode,
        })
    }

    /// Python's `_validate_temp_artifact`.
    pub fn validate(value: &Value) -> Option<Self> {
        let map = value.as_object()?;
        let text = |name: &str| {
            map.get(name).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned)
        };
        let allocation_id = text("allocation_id")?;
        let file_path = text("file_path")?;
        let thread_key = text("thread_key")?;
        let turn_id = text("turn_id")?;
        let created_by_tool_call_id = text("created_by_tool_call_id")?;
        let file_device = map.get("file_device")?.as_u64()?;
        let file_inode = map.get("file_inode")?.as_u64()?;
        let path = Path::new(&file_path);
        let named = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with(TEMP_ARTIFACT_PREFIX));
        if !path.is_absolute() || !named {
            return None;
        }
        Some(Self {
            allocation_id,
            file_path,
            thread_key,
            turn_id,
            created_by_tool_call_id,
            file_device,
            file_inode,
        })
    }
}

/// Python's `AutoTempArtifactMutation`: creates (`artifact`) or removes
/// (`None`) one exact record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TempArtifactMutation {
    /// `allocation_id`.
    pub allocation_id: String,
    /// `artifact`.
    pub artifact: Option<TempArtifact>,
}

impl TempArtifactMutation {
    /// The state value.
    pub fn to_value(&self) -> Value {
        json!({
            "allocation_id": self.allocation_id,
            "artifact": self.artifact.as_ref().map(TempArtifact::to_value),
        })
    }

    /// Python's `_validate_temp_artifact_mutation`.
    pub fn validate(file_path: &str, value: &Value) -> Option<Self> {
        if file_path.is_empty() {
            return None;
        }
        let map = value.as_object()?;
        let allocation_id = map.get("allocation_id")?.as_str().filter(|s| !s.is_empty())?;
        match map.get("artifact") {
            None | Some(Value::Null) => {
                Some(Self { allocation_id: allocation_id.to_owned(), artifact: None })
            }
            Some(raw) => {
                let artifact = TempArtifact::validate(raw)?;
                if artifact.file_path != file_path || artifact.allocation_id != allocation_id {
                    return None;
                }
                Some(Self { allocation_id: allocation_id.to_owned(), artifact: Some(artifact) })
            }
        }
    }
}

/// Python's `_merge_temp_artifacts`, the channel's reducer: exact records
/// created or removed without replacing unrelated ones.
pub fn merge_temp_artifacts(current: Option<Value>, updates: Value) -> Value {
    let mut merged: BTreeMap<String, TempArtifactMutation> = BTreeMap::new();
    if let Some(Value::Object(current)) = &current {
        for (file_path, raw) in current {
            if let Some(mutation) = TempArtifactMutation::validate(file_path, raw)
                && mutation.artifact.is_some()
            {
                merged.insert(file_path.clone(), mutation);
            }
        }
    }
    if let Value::Object(updates) = &updates {
        for (file_path, raw) in updates {
            let Some(mutation) = TempArtifactMutation::validate(file_path, raw) else { continue };
            let existing = merged.get(file_path);
            if mutation.artifact.is_none() {
                if existing.is_some_and(|e| e.allocation_id == mutation.allocation_id) {
                    merged.remove(file_path);
                }
                continue;
            }
            if existing.is_none_or(|e| e.allocation_id == mutation.allocation_id) {
                merged.insert(file_path.clone(), mutation);
            }
        }
    }
    Value::Object(
        merged
            .into_iter()
            .map(|(path, mutation)| (path, mutation.to_value()))
            .collect::<Map<_, _>>(),
    )
}

/// Python's `_active_temp_artifacts`: the valid active records of a state.
pub fn active_temp_artifacts(data: &BTreeMap<String, Value>) -> BTreeMap<String, TempArtifact> {
    let Some(Value::Object(raw)) = data.get(TEMP_ARTIFACT_STATE_KEY) else {
        return BTreeMap::new();
    };
    raw.iter()
        .filter_map(|(path, value)| {
            let artifact = TempArtifactMutation::validate(path, value)?.artifact?;
            Some((path.clone(), artifact))
        })
        .collect()
}

/// One gated call's checkpoint-safe disposition, Python's `PlannedDecision`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedDecision {
    /// `tool_call_id`.
    pub tool_call_id: String,
    /// `disposition`.
    pub disposition: String,
    /// `category`.
    pub category: String,
    /// `reason`.
    pub reason: String,
    /// `path`: `deterministic`, `classifier` or `fallback`.
    pub path: String,
}

impl PlannedDecision {
    /// A decision.
    pub fn new(
        tool_call_id: &str,
        disposition: &str,
        category: &str,
        reason: impl Into<String>,
        path: &str,
    ) -> Self {
        Self {
            tool_call_id: tool_call_id.to_owned(),
            disposition: disposition.to_owned(),
            category: category.to_owned(),
            reason: reason.into(),
            path: path.to_owned(),
        }
    }

    fn to_value(&self) -> Value {
        json!({
            "tool_call_id": self.tool_call_id,
            "disposition": self.disposition,
            "category": self.category,
            "reason": self.reason,
            "path": self.path,
        })
    }
}

/// Python's `AutoDecisionPlan`: the private checkpoint record joining the
/// model output to the after-model routing.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoDecisionPlan {
    /// `batch_id`.
    pub batch_id: String,
    /// `thread_key`.
    pub thread_key: String,
    /// `mode_at_proposal`.
    pub mode_at_proposal: String,
    /// `effective_approval_mode`.
    pub effective_approval_mode: Option<String>,
    /// `approval_mode_tags`.
    pub approval_mode_tags: Vec<String>,
    /// `approval_mode_metadata`.
    pub approval_mode_metadata: BTreeMap<String, String>,
    /// `phase`: `planned` or `routed`.
    pub phase: String,
    /// `manual_gated_ids`.
    pub manual_gated_ids: Vec<String>,
    /// `decisions`.
    pub decisions: Vec<PlannedDecision>,
    /// `pending_result_ids`.
    pub pending_result_ids: Vec<String>,
    /// `processed_result_ids`.
    pub processed_result_ids: Vec<String>,
    /// `counters_applied`.
    pub counters_applied: bool,
    /// `fallback_reason`: a code of [`FALLBACK_REASON_CODES`] or prose.
    pub fallback_reason: Option<String>,
    /// `review_tool_call_ids`.
    pub review_tool_call_ids: Vec<String>,
}

impl AutoDecisionPlan {
    /// The state value.
    pub fn to_value(&self) -> Value {
        json!({
            "batch_id": self.batch_id,
            "thread_key": self.thread_key,
            "mode_at_proposal": self.mode_at_proposal,
            "effective_approval_mode": self.effective_approval_mode,
            "approval_mode_tags": self.approval_mode_tags,
            "approval_mode_metadata": self.approval_mode_metadata,
            "phase": self.phase,
            "manual_gated_ids": self.manual_gated_ids,
            "decisions": self.decisions.iter().map(PlannedDecision::to_value).collect::<Vec<_>>(),
            "pending_result_ids": self.pending_result_ids,
            "processed_result_ids": self.processed_result_ids,
            "counters_applied": self.counters_applied,
            "fallback_reason": self.fallback_reason,
            "review_tool_call_ids": self.review_tool_call_ids,
        })
    }

    /// Reads a checkpointed plan whose shape is valid; the checks against
    /// the reply are [`validated_plan`](crate::approvals::auto::middleware)'s.
    pub fn from_value(raw: &Value) -> Option<Self> {
        let map = raw.as_object()?;
        let text = |name: &str| map.get(name).and_then(Value::as_str).map(str::to_owned);
        let strings = |name: &str| -> Option<Vec<String>> {
            map.get(name)?.as_array()?.iter().map(|v| v.as_str().map(str::to_owned)).collect()
        };
        let effective_approval_mode = match map.get("effective_approval_mode") {
            None | Some(Value::Null) => None,
            Some(Value::String(mode)) if parse_approval_mode(mode).is_some() => Some(mode.clone()),
            Some(_) => return None,
        };
        let approval_mode_tags = match map.get("approval_mode_tags") {
            None | Some(Value::Null) => Vec::new(),
            Some(_) => strings("approval_mode_tags")?,
        };
        let approval_mode_metadata = match map.get("approval_mode_metadata") {
            None | Some(Value::Null) => BTreeMap::new(),
            Some(Value::Object(meta)) => meta
                .iter()
                .map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_owned())))
                .collect::<Option<_>>()?,
            Some(_) => return None,
        };
        let mut decisions = Vec::new();
        for decision in map.get("decisions")?.as_array()? {
            let decision = decision.as_object()?;
            let field = |name: &str| decision.get(name).and_then(Value::as_str).map(str::to_owned);
            decisions.push(PlannedDecision {
                tool_call_id: field("tool_call_id")?,
                disposition: field("disposition")?,
                category: field("category")?,
                reason: field("reason")?,
                path: field("path")?,
            });
        }
        let fallback_reason = match map.get("fallback_reason") {
            None | Some(Value::Null) => None,
            Some(Value::String(reason)) => Some(reason.clone()),
            Some(_) => return None,
        };
        Some(Self {
            batch_id: text("batch_id")?,
            thread_key: text("thread_key")?,
            mode_at_proposal: text("mode_at_proposal")?,
            effective_approval_mode,
            approval_mode_tags,
            approval_mode_metadata,
            phase: text("phase")?,
            manual_gated_ids: strings("manual_gated_ids")?,
            decisions,
            pending_result_ids: strings("pending_result_ids")?,
            processed_result_ids: strings("processed_result_ids")?,
            counters_applied: map.get("counters_applied")?.as_bool()?,
            fallback_reason,
            review_tool_call_ids: Vec::new(),
        })
    }
}

/// Registers the reducers of the private channels, Python's
/// `Annotated[..., _merge_classifier_conversation]` and
/// `Annotated[..., _merge_temp_artifacts]`.
pub fn register_reducers() {
    langchain::agents::register_reducer(
        AUTO_CLASSIFIER_CONVERSATION_STATE_KEY,
        merge_classifier_conversation,
    );
    langchain::agents::register_reducer(TEMP_ARTIFACT_STATE_KEY, merge_temp_artifacts);
}
