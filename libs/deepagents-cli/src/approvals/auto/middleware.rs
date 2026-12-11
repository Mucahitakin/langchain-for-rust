//! Python's `AutoModeHITLMiddleware` (`auto_mode.py`): deterministic
//! policy, classifier review of gated tool calls in batches, the denial and
//! availability counters with their fallback to a person, the managed
//! scratch-file tools, and the Auto review events of the TUI.
//!
//! It takes the single `HumanInTheLoopMiddleware` slot of the main agent.
//! After each model call it records a checkpointed plan (`wrap_model_call`):
//! the dispositions of the gated calls, decided deterministically or by the
//! classifier model; after the model (`after_model`) it routes with the plan
//! and the live approval mode: denied calls get synthetic error results,
//! allowed ones run, and the rest go to a person through the usual approval
//! interrupt.
//!
//! A difference that remains: LangSmith trace tags and spans are not
//! attached (the port has no LangSmith run tree).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::FutureExt;
use futures::future::{BoxFuture, Shared};
use langchain::agents::middleware::{
    Description, EDITED_TOOL_CALLS_KEY, ExtendedModelResponse, Hook, HookKind, Hooks,
    HumanInTheLoop, InterruptOnConfig, Jump, Middleware, ModelRequest, NextModel, NextTool,
    ToolRequest,
};
use langchain::agents::{Action, ActionRequest, DecisionKind, HitlRequest, ReviewConfig};
use langchain::agents::{AgentState, AgentTool, AgentUpdate, StateSchema, ToolOutput};
use langchain::language_models::ChatModel;
use langchain::tools::ToolDefinition;
use langchain_core::language_models::{
    ChatRequest, StructuredOutputMethod, StructuredOutputOptions, StructuredSchema,
    with_structured_output,
};
use langchain_core::utils::python::{repr_str, repr_str_list, repr_value};
use langchain_core::{Error, Message, Result, Runnable, ToolCall, ToolMessage};
use langgraph::Context;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::context::{
    CLASSIFIER_POLICY, ClassifierInputs, EvidenceIdentity, classifier_context, context_str,
    latest_turn_id, trusted_thread_key,
};
use super::rules::{
    REASON_LIMIT, WRITE_PATH_TOOLS, deterministic_allow, sanitize_auto_reason,
    unresolvable_write_path_reason,
};
use super::state::{
    AUTO_CLASSIFIER_CONVERSATION_STATE_KEY, AUTO_DECISION_CATEGORIES, AUTO_DECISION_PLAN_STATE_KEY,
    AutoDecisionPlan, AutoModeCounters, CONSECUTIVE_DENIAL_FALLBACK,
    CONSECUTIVE_UNAVAILABLE_FALLBACK, ClassifierConversation, ClassifierTurn, DISPOSITIONS,
    FALLBACK_REASON_CODES, MAX_CLASSIFIER_CONVERSATION_TURNS, PlannedDecision,
    TEMP_ARTIFACT_STATE_KEY, TOTAL_DENIAL_FALLBACK, read_counters, register_reducers,
    write_counters,
};
use super::temp::{CreateTempArtifact, DeleteTempArtifact, managed_path_rejection};
use crate::approvals::mode::{
    ApprovalMode, ContextView, coerce_approval_mode, hook_permission_behavior, parse_approval_mode,
    read_approval_mode_from_store,
};

/// Python's `AUTO_MODE_EVENT_TYPE`.
pub const AUTO_MODE_EVENT_TYPE: &str = "auto_mode";
/// Python's `AUTO_DENIED_METADATA_KEY`: set on a synthetic Auto denial.
pub const AUTO_DENIED_METADATA_KEY: &str = "deepagents_code_auto_denied";
/// Python's `_CLASSIFIER_CONSTRUCTION_TIMEOUT_SECONDS`.
pub const CLASSIFIER_CONSTRUCTION_TIMEOUT_SECONDS: f64 = 30.0;
/// Python's `_CLASSIFIER_RETRY_DELAY_FRACTION`.
pub const CLASSIFIER_RETRY_DELAY_FRACTION: f64 = 0.25;
/// Python's `_MAX_EMITTED_EVENT_SCOPES`.
const MAX_EMITTED_EVENT_SCOPES: usize = 8;
/// Python's `_MAX_PENDING_EVENT_SCOPES`.
const MAX_PENDING_EVENT_SCOPES: usize = 32;
/// Python's `_MAX_CLASSIFIER_MODEL_CACHE`.
const MAX_CLASSIFIER_MODEL_CACHE: usize = 4;
/// Python's `_CLASSIFIER_CONVERSATION_VERSION`.
const CLASSIFIER_CONVERSATION_VERSION: u64 = 3;
/// Python's `DEFAULT_MODEL_RETRIES`: the auxiliary retry budget of a model
/// without one of its own.
const DEFAULT_MODEL_RETRIES: u32 = 5;
/// Python's `_MIN_SECRET_LENGTH`.
const MIN_SECRET_LENGTH: usize = 8;
/// Python's `HumanInTheLoopMiddleware` default description prefix.
const DESCRIPTION_PREFIX: &str = "Tool execution requires approval";
/// Python's `_ClassifierBatch` schema name.
const CLASSIFIER_SCHEMA_NAME: &str = "_ClassifierBatch";

/// Builds a classifier model from a `provider:model` spec.
pub type ClassifierBuilder =
    Arc<dyn Fn(&str) -> std::result::Result<Arc<dyn ChatModel>, String> + Send + Sync>;

/// Python's `_ClassifierBatch.model_json_schema()`.
pub fn classifier_batch_schema() -> Value {
    json!({
        "$defs": {
            "AutoDecisionCategory": {
                "description": "Classifier denial categories exposed to the agent and TUI.",
                "enum": AUTO_DECISION_CATEGORIES,
                "title": "AutoDecisionCategory",
                "type": "string",
            },
            "_IndexedClassifierVerdict": {
                "additionalProperties": false,
                "description": "One verdict identified by its position in the current review batch.",
                "properties": {
                    "decision": {"enum": ["allow", "deny"], "title": "Decision", "type": "string"},
                    "category": {"$ref": "#/$defs/AutoDecisionCategory"},
                    "reason": {"title": "Reason", "type": "string"},
                    "action_index": {"minimum": 0, "title": "Action Index", "type": "integer"},
                },
                "required": ["decision", "category", "reason", "action_index"],
                "title": "_IndexedClassifierVerdict",
                "type": "object",
            },
        },
        "additionalProperties": false,
        "description": "Stable provider-facing schema independent of action IDs and batch size.",
        "properties": {
            "decisions": {
                "items": {"$ref": "#/$defs/_IndexedClassifierVerdict"},
                "title": "Decisions",
                "type": "array",
            },
        },
        "required": ["decisions"],
        "title": CLASSIFIER_SCHEMA_NAME,
        "type": "object",
    })
}

/// Python's `json.dumps(value, sort_keys=True, separators=(",", ":"))` of
/// an ASCII value.
fn sorted_compact(value: &Value) -> String {
    crate::mcp::trust::canonical_json(value)
}

/// Python's `json.dumps(payload, sort_keys=True)` of a flat object.
fn sorted_default(payload: &Map<String, Value>) -> String {
    let mut keys: Vec<&String> = payload.keys().collect();
    keys.sort();
    let items: Vec<String> = keys
        .into_iter()
        .map(|k| {
            format!(
                "{}: {}",
                super::context::json_dumps_ascii_compact(&json!(k)),
                super::context::json_dumps_ascii_compact(&payload[k])
            )
        })
        .collect();
    format!("{{{}}}", items.join(", "))
}

/// One verdict, Python's `_IndexedClassifierVerdict`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    /// `decision`: `allow` or `deny`.
    pub decision: String,
    /// `category`.
    pub category: String,
    /// `reason`.
    pub reason: String,
    /// `action_index`.
    pub action_index: usize,
}

/// Python's `_ClassifierBatch.model_validate`: the verdicts, or the
/// validation failure.
pub fn validate_classifier_batch(value: &Value) -> std::result::Result<Vec<Verdict>, String> {
    let map = value.as_object().ok_or("Input should be a valid dictionary")?;
    if let Some(extra) = map.keys().find(|k| *k != "decisions") {
        return Err(format!("{extra}: Extra inputs are not permitted"));
    }
    let items = map
        .get("decisions")
        .ok_or("decisions: Field required")?
        .as_array()
        .ok_or("decisions: Input should be a valid list")?;
    let mut verdicts = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let item = item.as_object().ok_or(format!("decisions.{index}: not a dictionary"))?;
        for key in item.keys() {
            if !matches!(key.as_str(), "decision" | "category" | "reason" | "action_index") {
                return Err(format!("decisions.{index}.{key}: Extra inputs are not permitted"));
            }
        }
        let decision = item
            .get("decision")
            .and_then(Value::as_str)
            .filter(|d| matches!(*d, "allow" | "deny"))
            .ok_or(format!("decisions.{index}.decision: Input should be 'allow' or 'deny'"))?;
        let category = item
            .get("category")
            .and_then(Value::as_str)
            .filter(|c| AUTO_DECISION_CATEGORIES.contains(c))
            .ok_or(format!("decisions.{index}.category: invalid enum member"))?;
        let reason = item
            .get("reason")
            .and_then(Value::as_str)
            .ok_or(format!("decisions.{index}.reason: Input should be a valid string"))?;
        let action_index = item
            .get("action_index")
            .filter(|v| v.is_u64() || v.is_i64())
            .and_then(Value::as_i64)
            .ok_or(format!("decisions.{index}.action_index: Input should be a valid integer"))?;
        let action_index = usize::try_from(action_index).map_err(|_| {
            format!("decisions.{index}.action_index: Input should be greater than or equal to 0")
        })?;
        if decision == "deny" && reason.trim().is_empty() {
            return Err(format!("decisions.{index}: Value error, deny decisions require a reason"));
        }
        verdicts.push(Verdict {
            decision: decision.to_owned(),
            category: category.to_owned(),
            reason: reason.to_owned(),
            action_index,
        });
    }
    Ok(verdicts)
}

/// Python's `_ClassifierBatch.model_dump_json()`.
fn dump_verdicts(verdicts: &[Verdict]) -> String {
    let decisions: Vec<Value> = verdicts
        .iter()
        .map(|v| {
            json!({
                "decision": v.decision,
                "category": v.category,
                "reason": v.reason,
                "action_index": v.action_index,
            })
        })
        .collect();
    serde_json::to_string(&json!({"decisions": decisions})).unwrap_or_default()
}

/// Python's `_bind_classifier_verdicts`: the verdicts by call id, when they
/// cover every reviewed call exactly once.
fn bind_verdicts(
    verdicts: Vec<Verdict>,
    calls: &[&ToolCall],
) -> std::result::Result<Vec<(String, Verdict)>, ReviewError> {
    let indexes: Vec<usize> = verdicts.iter().map(|v| v.action_index).collect();
    let unique: BTreeSet<usize> = indexes.iter().copied().collect();
    let expected: BTreeSet<usize> = (0..calls.len()).collect();
    if indexes.len() != calls.len() || unique != expected {
        return Err(ReviewError::Value(
            "Classifier result did not contain exactly one decision per reviewed call".into(),
        ));
    }
    Ok(verdicts.into_iter().map(|v| (calls[v.action_index].id.clone(), v)).collect())
}

/// Why a review failed, Python's exception types of `_review_batch`.
#[derive(Debug)]
pub enum ReviewError {
    /// `_ClassifierConstructionDeadlineExceededError`.
    ConstructionDeadline {
        /// The spec.
        spec: String,
        /// The budget.
        seconds: f64,
    },
    /// `_ClassifierDeadlineExceededError`.
    Deadline(f64),
    /// `_ClassifierModelUnavailableError`.
    ModelUnavailable(String),
    /// Pydantic's `ValidationError`.
    Validation(String),
    /// `ValueError`.
    Value(String),
    /// A provider or runtime error.
    Model(Error),
}

/// Python's `f"{seconds:g}"`.
fn g(seconds: f64) -> String {
    crate::configuration::float_repr(seconds).trim_end_matches(".0").to_owned()
}

impl ReviewError {
    /// Python's `type(exc).__name__`.
    pub fn type_name(&self) -> String {
        match self {
            Self::ConstructionDeadline { .. } => {
                "_ClassifierConstructionDeadlineExceededError".into()
            }
            Self::Deadline(_) => "_ClassifierDeadlineExceededError".into(),
            Self::ModelUnavailable(_) => "_ClassifierModelUnavailableError".into(),
            Self::Validation(_) => "ValidationError".into(),
            Self::Value(_) => "ValueError".into(),
            Self::Model(error) => model_error_type_name(error),
        }
    }

    /// Python's `str(exc)`.
    pub fn message(&self) -> String {
        match self {
            Self::ConstructionDeadline { spec, seconds } => format!(
                "classifier model {} construction exceeded {}s",
                repr_str(spec),
                g(*seconds)
            ),
            Self::Deadline(seconds) => {
                format!("local classifier deadline exceeded after {}s", g(*seconds))
            }
            Self::ModelUnavailable(spec) => {
                format!("could not create classifier model {}", repr_str(spec))
            }
            Self::Validation(text) | Self::Value(text) => text.clone(),
            Self::Model(error) => error.to_string(),
        }
    }
}

/// Python's `type(exc).__name__` of a model error.
fn model_error_type_name(error: &Error) -> String {
    match error.model_error_kind() {
        Some(kind) => kind.python_name().to_owned(),
        None => match error {
            Error::Parse(_) => "OutputParserException".into(),
            Error::InvalidInput(_) => "ValueError".into(),
            Error::Timeout(_) => "TimeoutError".into(),
            _ => "Exception".into(),
        },
    }
}

/// Python's `classifier_unavailable_reason`: a safe reason for a failed
/// review, without provider text.
pub fn classifier_unavailable_reason(
    error: &ReviewError,
    timeout_seconds: f64,
    model_name: Option<&str>,
    spec: Option<&str>,
) -> String {
    if let ReviewError::ConstructionDeadline { spec, seconds } = error {
        return format!(
            "configured classifier model {spec} could not be built within {}s",
            g(*seconds)
        );
    }
    let prefix = match (spec, model_name) {
        (Some(spec), _) => format!("configured classifier model {spec}"),
        (None, Some(name)) => format!("classifier model {name}"),
        (None, None) => "classifier".to_owned(),
    };
    match error {
        ReviewError::Deadline(_) => {
            format!("{prefix} did not respond within {}s", g(timeout_seconds))
        }
        ReviewError::ModelUnavailable(spec) => {
            format!("configured classifier model {spec} is unavailable")
        }
        _ if spec.is_some() || model_name.is_some() => {
            format!("{prefix} failed ({})", error.type_name())
        }
        _ => format!("failed ({})", error.type_name()),
    }
}

/// Python's `_is_classifier_context_overflow`.
pub fn is_classifier_context_overflow(error: &Error) -> bool {
    if matches!(error, Error::ContextOverflow { .. }) {
        return true;
    }
    let Error::Provider { status: Some(400 | 413 | 422), message, .. } = error else {
        return false;
    };
    let lowered = message.to_lowercase();
    [
        "context_length_exceeded",
        "contextwindowexceedederror",
        "maximum context length",
        "exceeds the context window",
        "exceeds the available context size",
        "context window exceeded",
        "context limit exceeded",
        "input tokens exceed the configured limit",
        "prompt is too long",
    ]
    .iter()
    .any(|marker| lowered.contains(marker))
}

/// Python's `_known_credential_values`: credential values in the
/// environment and the credential store, longest first.
pub fn known_credential_values(env: &crate::env::Env, paths: &crate::paths::Paths) -> Vec<String> {
    let mut values: BTreeSet<String> = BTreeSet::new();
    for (name, value) in env.vars() {
        if super::rules::secret_key_search(name) && value.chars().count() >= MIN_SECRET_LENGTH {
            values.insert(value.clone());
        }
    }
    match crate::auth::load_credentials(paths) {
        Ok(credentials) => {
            for (_, credential) in credentials {
                if credential.key.chars().count() >= MIN_SECRET_LENGTH {
                    values.insert(credential.key);
                }
            }
        }
        Err(_) => tracing::debug!("Could not load stored credential values for Auto redaction"),
    }
    let mut values: Vec<String> = values.into_iter().collect();
    values.sort_by_key(|v| std::cmp::Reverse(v.chars().count()));
    values
}

/// Python's `f"{model.__class__.__module__}.{model.__class__.__qualname__}"`
/// for the class `init_chat_model` builds for a provider; another provider
/// keeps its own name.
pub fn python_model_class(provider: &str) -> String {
    let class = match provider {
        "anthropic" => "langchain_anthropic.chat_models.ChatAnthropic",
        "openai" => "langchain_openai.chat_models.base.ChatOpenAI",
        "azure_openai" => "langchain_openai.chat_models.azure.AzureChatOpenAI",
        "google_genai" => "langchain_google_genai.chat_models.ChatGoogleGenerativeAI",
        "google_vertexai" => "langchain_google_vertexai.chat_models.ChatVertexAI",
        "google_anthropic_vertex" => "langchain_google_vertexai.model_garden.ChatAnthropicVertex",
        "bedrock" => "langchain_aws.chat_models.bedrock.ChatBedrock",
        "bedrock_converse" => "langchain_aws.chat_models.bedrock_converse.ChatBedrockConverse",
        "cohere" => "langchain_cohere.chat_models.ChatCohere",
        "fireworks" => "langchain_fireworks.chat_models.ChatFireworks",
        "together" => "langchain_together.chat_models.ChatTogether",
        "mistralai" => "langchain_mistralai.chat_models.ChatMistralAI",
        "huggingface" => "langchain_huggingface.chat_models.huggingface.ChatHuggingFace",
        "groq" => "langchain_groq.chat_models.ChatGroq",
        "ollama" => "langchain_ollama.chat_models.ChatOllama",
        "deepseek" => "langchain_deepseek.chat_models.ChatDeepSeek",
        "xai" => "langchain_xai.chat_models.ChatXAI",
        "perplexity" => "langchain_perplexity.chat_models.ChatPerplexity",
        "ibm" => "langchain_ibm.chat_models.ChatWatsonx",
        "nvidia" => "langchain_nvidia_ai_endpoints.chat_models.ChatNVIDIA",
        "openrouter" => "langchain_openrouter.chat_models.ChatOpenRouter",
        "baseten" => "langchain_baseten.chat_models.ChatBaseten",
        other => return other.to_owned(),
    };
    class.to_owned()
}

/// Python's `_batch_id`: the SHA-256 of the call ids.
pub fn batch_id(calls: &[&ToolCall]) -> String {
    let joined: Vec<&str> = calls.iter().map(|c| c.id.as_str()).collect();
    crate::mcp::trust::hex(&Sha256::digest(joined.join("\0").as_bytes()))
}

/// Python's `_tool_call_id`.
fn require_ids(calls: &[&ToolCall]) -> Result<()> {
    if calls.iter().any(|c| c.id.is_empty()) {
        return Err(Error::InvalidInput(
            "Auto mode requires every proposed tool call to have an ID".into(),
        ));
    }
    Ok(())
}

/// Python's `_review_tool_call_ids`.
fn review_tool_call_ids(raw: Option<&Value>, valid: &BTreeSet<String>) -> Vec<String> {
    let Some(ids) = raw.and_then(|p| p.get("review_tool_call_ids")).and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let mut seen = BTreeSet::new();
    ids.iter()
        .filter_map(Value::as_str)
        .filter(|id| valid.contains(*id) && seen.insert((*id).to_owned()))
        .map(str::to_owned)
        .collect()
}

/// The live mode and its fixed fallback reason, Python's
/// `ApprovalModeResolution`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Resolution {
    mode: ApprovalMode,
    unavailable: bool,
}

/// Python's `_live_mode`.
async fn live_mode(context: &Context) -> Resolution {
    let Some(key) = trusted_thread_key(context) else {
        tracing::warn!("Approval-mode Store key is missing or invalid; using Manual");
        return Resolution { mode: ApprovalMode::Manual, unavailable: true };
    };
    match read_approval_mode_from_store(context.store(), Some(&key)).await {
        Some(mode) => Resolution { mode, unavailable: false },
        None => Resolution { mode: ApprovalMode::Manual, unavailable: true },
    }
}

/// Python's `_approval_mode_telemetry`: tags and metadata of a resolution.
fn approval_mode_telemetry(
    context: &Context,
    resolution: Resolution,
) -> (Vec<String>, BTreeMap<String, String>) {
    let mode = resolution.mode.as_str();
    let mut metadata = BTreeMap::from([("effective_approval_mode".to_owned(), mode.to_owned())]);
    let mut tags = Vec::new();
    if let Some(client) =
        context_str(context, "approval_mode").filter(|m| parse_approval_mode(m).is_some())
    {
        metadata.insert("client_approval_mode".into(), client.clone());
        metadata.insert("server_approval_mode".into(), mode.to_owned());
        if client != mode {
            tags.push("approval_mode:mismatch".to_owned());
            metadata.insert("approval_mode_warning".into(), "client_server_mismatch".into());
            tracing::warn!(
                "Approval mode mismatch client_approval_mode={client} server_approval_mode={mode}"
            );
        }
    }
    if resolution.unavailable {
        let (fallback_tags, fallback_metadata) = fallback_telemetry("approval_mode_unavailable");
        tags.extend(fallback_tags);
        metadata.extend(fallback_metadata);
    }
    (tags, metadata)
}

/// Python's `_fallback_telemetry`.
fn fallback_telemetry(reason: &str) -> (Vec<String>, BTreeMap<String, String>) {
    (
        vec!["approval_mode:fallback".into(), "approval_mode:store_unavailable".into()],
        BTreeMap::from([("approval_mode_fallback_reason".to_owned(), reason.to_owned())]),
    )
}

/// Emits `review_completed` with nothing approved when a reviewed batch
/// ends before its plan is recorded.
struct CompletionGuard {
    context: Context,
    batch_id: String,
    tool_call_ids: Vec<String>,
    armed: bool,
}

impl Drop for CompletionGuard {
    fn drop(&mut self) {
        if self.armed {
            AutoModeHitl::emit_review_event(
                &self.context,
                "review_completed",
                &self.batch_id,
                &self.tool_call_ids,
                &[],
            );
        }
    }
}

/// The in-process event ledger, Python's `_emitted_events` and
/// `_pending_event_scopes`.
#[derive(Default)]
struct Ledger {
    emitted: Vec<(String, BTreeSet<String>)>,
    pending: Vec<String>,
}

impl Ledger {
    fn trim(&mut self) {
        let completed: Vec<String> = self
            .emitted
            .iter()
            .map(|(scope, _)| scope.clone())
            .filter(|scope| !self.pending.contains(scope))
            .collect();
        let excess = completed.len().saturating_sub(MAX_EMITTED_EVENT_SCOPES);
        for scope in completed.into_iter().take(excess) {
            self.emitted.retain(|(s, _)| *s != scope);
        }
    }

    fn pin(&mut self, scope: &str) {
        self.pending.retain(|s| s != scope);
        self.pending.push(scope.to_owned());
        while self.pending.len() > MAX_PENDING_EVENT_SCOPES {
            let stale = self.pending.remove(0);
            tracing::debug!(
                "Auto event scope {stale} unpinned by the pending cap; a late resume may repeat \
                 its transcript line"
            );
        }
        self.trim();
    }

    fn complete(&mut self, scope: &str) {
        self.pending.retain(|s| s != scope);
        self.trim();
    }
}

/// Classifier models built from specs, cached per spec, with one shared
/// construction per spec (Python's `_classifier_model_cache` and
/// `_classifier_model_constructions`).
type Construction = Shared<BoxFuture<'static, std::result::Result<Arc<dyn ChatModel>, String>>>;

#[derive(Default)]
struct ClassifierModels {
    cache: Mutex<Vec<(String, Arc<dyn ChatModel>)>>,
    constructions: Mutex<HashMap<String, Construction>>,
}

impl ClassifierModels {
    fn cached(&self, spec: &str) -> Option<Arc<dyn ChatModel>> {
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        let position = cache.iter().position(|(s, _)| s == spec)?;
        let entry = cache.remove(position);
        let model = Arc::clone(&entry.1);
        cache.push(entry);
        Some(model)
    }

    fn insert(&self, spec: &str, model: Arc<dyn ChatModel>) {
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        cache.retain(|(s, _)| s != spec);
        cache.push((spec.to_owned(), model));
        while cache.len() > MAX_CLASSIFIER_MODEL_CACHE {
            cache.remove(0);
        }
    }

    fn evict(&self, spec: &str) {
        self.cache.lock().unwrap_or_else(PoisonError::into_inner).retain(|(s, _)| s != spec);
    }
}

/// What [`AutoModeHitl`] is built with, Python's constructor arguments.
#[derive(Clone)]
pub struct AutoModeSettings {
    /// `worktree_root`: the trusted repository boundary.
    pub worktree_root: PathBuf,
    /// `shell_allow_list`: the restrictive configured shell entries.
    pub shell_allow_list: Vec<String>,
    /// `classifier_timeout_seconds`.
    pub classifier_timeout_seconds: f64,
    /// `classifier_construction_timeout_seconds`.
    pub classifier_construction_timeout_seconds: f64,
    /// `classifier_model`: a spec, `None` or
    /// [`INHERIT_CLASSIFIER_MODEL`](crate::configuration::INHERIT_CLASSIFIER_MODEL)
    /// to review with the main model.
    pub classifier_model: Option<String>,
    /// Builds the model of a spec.
    pub classifier_builder: Option<ClassifierBuilder>,
    /// `cli_max_retries`: the retry budget of the classifier calls.
    pub cli_max_retries: Option<u32>,
    /// `_known_credential_values(environ)`.
    pub known_secrets: Vec<String>,
    /// `trusted_ask_user_tool`, by its definition.
    pub trusted_ask_user_tool: Option<ToolDefinition>,
    /// `trusted_compaction_tool`, by its definition.
    pub trusted_compaction_tool: Option<ToolDefinition>,
    /// The metadata of the MCP tools, by name (Python's `tool.metadata`).
    pub mcp_metadata: BTreeMap<String, Map<String, Value>>,
}

impl AutoModeSettings {
    /// Settings for a worktree with Python's defaults.
    pub fn new(worktree_root: PathBuf) -> Self {
        Self {
            worktree_root,
            shell_allow_list: Vec::new(),
            classifier_timeout_seconds:
                crate::configuration::AUTO_CLASSIFIER_TIMEOUT_SECONDS_DEFAULT,
            classifier_construction_timeout_seconds: CLASSIFIER_CONSTRUCTION_TIMEOUT_SECONDS,
            classifier_model: None,
            classifier_builder: None,
            cli_max_retries: None,
            known_secrets: Vec::new(),
            trusted_ask_user_tool: None,
            trusted_compaction_tool: None,
            mcp_metadata: BTreeMap::new(),
        }
    }
}

/// Python's `AutoModeHITLMiddleware`.
pub struct AutoModeHitl {
    interrupt_on: BTreeMap<String, InterruptOnConfig>,
    inner: HumanInTheLoop,
    settings: AutoModeSettings,
    worktree_root: PathBuf,
    trusted_environment: Map<String, Value>,
    models: Arc<ClassifierModels>,
    ledger: Mutex<Ledger>,
    create_tool: Arc<CreateTempArtifact>,
    delete_tool: Arc<DeleteTempArtifact>,
    runtime_ids: AtomicU64,
}

/// A decision's effects, from [`AutoModeHitl::human_review`].
#[derive(Default)]
struct Reviewed {
    messages: Vec<ToolMessage>,
    edits: Map<String, Value>,
    approved: bool,
}

impl AutoModeHitl {
    /// The middleware for this shared Manual interrupt map.
    ///
    /// # Errors
    ///
    /// Python's `ValueError`s: a trusted tool with the wrong name, a
    /// timeout that is not a positive finite number, or a configuration
    /// without decisions.
    pub fn new(
        interrupt_on: Vec<(String, InterruptOnConfig)>,
        settings: AutoModeSettings,
    ) -> Result<Self> {
        if settings.trusted_ask_user_tool.as_ref().is_some_and(|t| t.name != "ask_user") {
            return Err(Error::InvalidInput("trusted_ask_user_tool must be named ask_user".into()));
        }
        if settings
            .trusted_compaction_tool
            .as_ref()
            .is_some_and(|t| t.name != "compact_conversation")
        {
            return Err(Error::InvalidInput(
                "trusted_compaction_tool must be named compact_conversation".into(),
            ));
        }
        for (name, budget) in [
            ("classifier_timeout_seconds", settings.classifier_timeout_seconds),
            (
                "classifier_construction_timeout_seconds",
                settings.classifier_construction_timeout_seconds,
            ),
        ] {
            if !budget.is_finite() || budget <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "{name} must be a positive finite number, got {}",
                    crate::configuration::float_repr(budget)
                )));
            }
        }
        register_reducers();
        let mut map = interrupt_on;
        map.retain(|(name, _)| name != "create_temp_artifact" && name != "delete_temp_artifact");
        map.push((
            "create_temp_artifact".into(),
            InterruptOnConfig::new([DecisionKind::Approve, DecisionKind::Reject])
                .with_description("Create an exclusively allocated OS-temp scratch file."),
        ));
        map.push((
            "delete_temp_artifact".into(),
            InterruptOnConfig::new([DecisionKind::Approve, DecisionKind::Reject])
                .with_description("Delete an exact current-request OS-temp scratch file."),
        ));
        let inner = HumanInTheLoop::new(map.clone())?;
        let interrupt_on: BTreeMap<String, InterruptOnConfig> = map.into_iter().collect();
        let worktree_root = crate::mcp::trust::resolve(&settings.worktree_root);
        let origin =
            super::git::read_git_remote_url_from_filesystem(&worktree_root).unwrap_or_default();
        let mut trusted_environment = Map::new();
        trusted_environment.insert("worktree_root".into(), json!(worktree_root.to_string_lossy()));
        trusted_environment
            .insert("origin_remote".into(), json!(super::rules::redact_remote(&origin)));
        Ok(Self {
            interrupt_on,
            inner,
            settings,
            worktree_root,
            trusted_environment,
            models: Arc::default(),
            ledger: Mutex::default(),
            create_tool: Arc::new(CreateTempArtifact::default()),
            delete_tool: Arc::new(DeleteTempArtifact::default()),
            runtime_ids: AtomicU64::new(1),
        })
    }

    fn is_gated(&self, name: &str) -> bool {
        self.interrupt_on.contains_key(name)
    }

    fn sanitize(&self, text: &str) -> String {
        sanitize_auto_reason(text, &self.settings.known_secrets)
    }

    /// Python's `_classifier_spec`: the spec of this request (`None`:
    /// inherit the main model).
    fn classifier_spec(&self, context: &Context) -> Option<String> {
        let inherit = crate::configuration::INHERIT_CLASSIFIER_MODEL;
        if let Some(spec) = context_str(context, "classifier_model") {
            if spec == inherit {
                return None;
            }
            if !spec.trim().is_empty() {
                return Some(spec.trim().to_owned());
            }
        }
        match self.settings.classifier_model.as_deref() {
            Some(spec) if spec == inherit => None,
            Some(spec) => Some(spec.trim().to_owned()).filter(|s| !s.is_empty()),
            None => None,
        }
    }

    fn classifier_label(&self, context: &Context) -> String {
        self.classifier_spec(context).unwrap_or_else(|| "inherited".into())
    }

    /// Python's `_classifier_model`: the reviewing model and its spec.
    async fn classifier_model(
        &self,
        request: &ModelRequest,
    ) -> std::result::Result<(Arc<dyn ChatModel>, Option<String>), ReviewError> {
        let Some(spec) = self.classifier_spec(&request.context) else {
            return Ok((Arc::clone(&request.model), None));
        };
        if let Some(model) = self.models.cached(&spec) {
            return Ok((model, Some(spec)));
        }
        let construction = {
            let mut constructions =
                self.models.constructions.lock().unwrap_or_else(PoisonError::into_inner);
            constructions
                .entry(spec.clone())
                .or_insert_with(|| self.construct(spec.clone()))
                .clone()
        };
        match construction.await {
            Ok(model) => Ok((model, Some(spec))),
            Err(_) => Err(ReviewError::ModelUnavailable(spec)),
        }
    }

    /// Python's `_construct_classifier_model`: one detached construction
    /// that caches its model and outlives a batch deadline.
    fn construct(&self, spec: String) -> Construction {
        let builder = self.settings.classifier_builder.clone();
        let models = Arc::clone(&self.models);
        let task = tokio::spawn(async move {
            let built = match builder {
                Some(builder) => {
                    let spec_for = spec.clone();
                    tokio::task::spawn_blocking(move || builder(&spec_for))
                        .await
                        .unwrap_or_else(|e| Err(e.to_string()))
                }
                None => Err("no model factory".to_owned()),
            };
            match &built {
                Ok(model) => models.insert(&spec, Arc::clone(model)),
                Err(error) => {
                    tracing::warn!("Could not create Auto classifier model {spec}: {error}");
                }
            }
            models.constructions.lock().unwrap_or_else(PoisonError::into_inner).remove(&spec);
            built
        });
        async move { task.await.unwrap_or_else(|e| Err(e.to_string())) }.boxed().shared()
    }

    /// Python's `_classifier_conversation_identity`.
    fn conversation_identity(model: &dyn ChatModel, spec: Option<&str>) -> String {
        let payload = json!({
            "model_class": python_model_class(model.provider()),
            "model": model.model_name(),
            "spec": spec,
            "policy": crate::mcp::trust::hex(&Sha256::digest(CLASSIFIER_POLICY.as_bytes())),
            "schema": crate::mcp::trust::hex(&Sha256::digest(
                sorted_compact(&classifier_batch_schema()).as_bytes(),
            )),
            "version": CLASSIFIER_CONVERSATION_VERSION,
        });
        let text = payload.as_object().map(sorted_default).unwrap_or_default();
        crate::mcp::trust::hex(&Sha256::digest(text.as_bytes()))
    }

    /// Python's `_review_batch` and `_invoke_classifier`: the verdicts and
    /// the extended conversation.
    async fn review_batch(
        &self,
        request: &ModelRequest,
        calls: &[&ToolCall],
        all_calls: &[&ToolCall],
        dispositions: &BTreeMap<String, String>,
    ) -> std::result::Result<(Vec<(String, Verdict)>, ClassifierConversation), ReviewError> {
        let construction =
            Duration::try_from_secs_f64(self.settings.classifier_construction_timeout_seconds)
                .unwrap_or(Duration::from_secs(30));
        let (model, spec) =
            match tokio::time::timeout(construction, self.classifier_model(request)).await {
                Ok(result) => result?,
                Err(_) => {
                    return Err(ReviewError::ConstructionDeadline {
                        spec: self.classifier_label(&request.context),
                        seconds: self.settings.classifier_construction_timeout_seconds,
                    });
                }
            };
        let budget = Duration::try_from_secs_f64(self.settings.classifier_timeout_seconds)
            .unwrap_or(Duration::from_secs(20));
        // Python's recorder charges the review to the thread of the run.
        let review = tokio::time::timeout(
            budget,
            self.invoke_classifier(request, model, spec, calls, all_calls, dispositions),
        );
        match crate::cost_tracking::with_cost_scope(&request.context, review).await {
            Ok(result) => result,
            Err(_) => Err(ReviewError::Deadline(self.settings.classifier_timeout_seconds)),
        }
    }

    async fn invoke_classifier(
        &self,
        request: &ModelRequest,
        model: Arc<dyn ChatModel>,
        spec: Option<String>,
        calls: &[&ToolCall],
        all_calls: &[&ToolCall],
        dispositions: &BTreeMap<String, String>,
    ) -> std::result::Result<(Vec<(String, Verdict)>, ClassifierConversation), ReviewError> {
        let anthropic_native = model.provider() == "anthropic"
            && model.profile().is_some_and(|p| p.structured_output == Some(true));
        let options = if anthropic_native {
            StructuredOutputOptions::default().method(StructuredOutputMethod::JsonSchema)
        } else {
            StructuredOutputOptions::default()
        };
        let schema =
            StructuredSchema::from_value(classifier_batch_schema()).map_err(ReviewError::Model)?;
        let mut structured = with_structured_output::<Value>(Arc::clone(&model), schema, options)
            .map_err(ReviewError::Model)?;
        if spec.is_none() {
            // Primary-model settings travel only with the primary model.
            structured = structured.bind(ChatRequest {
                temperature: request.chat.temperature,
                max_tokens: request.chat.max_tokens,
                provider_options: request.chat.provider_options.clone(),
                ..ChatRequest::default()
            });
        } else if model.provider() == "anthropic" {
            // Distinct classifiers bypass prompt-caching middleware, so the
            // replayed prefix is cached here, as Python's `cache_control`.
            let mut anthropic = Map::new();
            anthropic.insert("cache_control".into(), json!({"type": "ephemeral", "ttl": "5m"}));
            let mut provider_options = Map::new();
            provider_options.insert("anthropic".into(), Value::Object(anthropic));
            structured =
                structured.bind(ChatRequest { provider_options, ..ChatRequest::default() });
        }
        let identity = Self::conversation_identity(model.as_ref(), spec.as_deref());
        let conversation = request
            .state
            .data
            .get(AUTO_CLASSIFIER_CONVERSATION_STATE_KEY)
            .and_then(ClassifierConversation::validate);
        if calls.is_empty() {
            return Err(ReviewError::Value(
                "Classifier review requires at least one action".into(),
            ));
        }
        let thread_key = trusted_thread_key(&request.context);
        let context_thread = context_str(&request.context, "thread_id");
        let context_turn = context_str(&request.context, "turn_id");
        let trusted_ask_user =
            self.settings.trusted_ask_user_tool.as_ref().is_some_and(|trusted| {
                request.chat.tools.iter().find(|t| t.name == "ask_user") == Some(trusted)
            });
        let metadata = |name: &str| -> Option<Map<String, Value>> {
            request
                .chat
                .tools
                .iter()
                .any(|t| t.name == name)
                .then(|| self.settings.mcp_metadata.get(name).cloned())
                .flatten()
        };
        let current = classifier_context(&ClassifierInputs {
            request_messages: &request.chat.messages,
            authorization_messages: &request.state.messages,
            data: &request.state.data,
            current_calls: calls,
            receipt_current_calls: all_calls,
            dispositions,
            tool_metadata: &metadata,
            trusted_environment: &self.trusted_environment,
            thread_key: thread_key.as_deref(),
            evidence: EvidenceIdentity {
                trusted_ask_user,
                context_thread_id: context_thread.as_deref(),
                execution_thread_id: request.context.thread_id(),
                context_turn_id: context_turn.as_deref(),
                thread_key_trusted: thread_key.is_some(),
            },
        });
        // Python's `_classifier_messages`.
        let mut turns: Vec<ClassifierTurn> = match &conversation {
            Some(c) if c.identity == identity => c.turns.clone(),
            _ => Vec::new(),
        };
        if turns.len() >= MAX_CLASSIFIER_CONVERSATION_TURNS {
            turns.clear();
        }
        let revision = conversation.as_ref().map_or(0, |c| c.revision);
        let mut messages = vec![Message::system(CLASSIFIER_POLICY)];
        for turn in &turns {
            messages.push(Message::human(turn.request.clone()));
            messages.push(Message::ai(turn.response.clone()));
        }
        messages.push(Message::human(current.clone()));

        let max_retries = self.settings.cli_max_retries.unwrap_or(DEFAULT_MODEL_RETRIES);
        let max_total_delay =
            self.settings.classifier_timeout_seconds * CLASSIFIER_RETRY_DELAY_FRACTION;
        let mut spent = 0.0;
        let mut attempt = 0;
        let result = loop {
            let outcome = match structured.invoke(messages.clone()).await {
                Err(error) if !turns.is_empty() && is_classifier_context_overflow(&error) => {
                    // Retry once with the policy and the current evidence only.
                    let first = messages.first().cloned();
                    let last = messages.last().cloned();
                    messages = first.into_iter().chain(last).collect();
                    turns.clear();
                    structured.invoke(messages.clone()).await
                }
                other => other,
            };
            match outcome {
                Ok(value) => break value,
                Err(error) => {
                    if !error.is_retryable() || attempt >= max_retries {
                        return Err(ReviewError::Model(error));
                    }
                    let delay =
                        error.retry_after().map_or_else(|| backoff(attempt), |d| d.as_secs_f64());
                    if spent + delay > max_total_delay {
                        tracing::warn!(
                            "Auxiliary model retries would wait {:.1}s past the total delay \
                             budget of {max_total_delay:.1}s; surfacing {} instead",
                            spent + delay - max_total_delay,
                            model_error_type_name(&error)
                        );
                        return Err(ReviewError::Model(error));
                    }
                    spent += delay;
                    attempt += 1;
                    tracing::warn!(
                        "Auxiliary model call failed with {}; retrying {attempt}/{max_retries}",
                        model_error_type_name(&error)
                    );
                    tokio::time::sleep(Duration::from_secs_f64(delay)).await;
                }
            }
        };
        let verdicts = validate_classifier_batch(&result.unwrap_or(Value::Null))
            .map_err(ReviewError::Validation)?;
        let response = dump_verdicts(&verdicts);
        let bound = bind_verdicts(verdicts, calls)?;
        turns.push(ClassifierTurn { request: current, response });
        let conversation = ClassifierConversation { identity, turns, revision: revision + 1 };
        Ok((bound, conversation))
    }

    /// Python's `_emit_event`.
    fn emit_event(context: &Context, payload: &Map<String, Value>) -> bool {
        let mut event = Map::new();
        event.insert("type".into(), json!(AUTO_MODE_EVENT_TYPE));
        event.extend(payload.clone());
        match context.emit(Value::Object(event)) {
            Ok(()) => true,
            Err(error) => {
                tracing::debug!("Could not emit Auto mode event: {error}");
                false
            }
        }
    }

    /// Python's `_emit_review_event`.
    fn emit_review_event(
        context: &Context,
        event: &str,
        batch_id: &str,
        tool_call_ids: &[String],
        approved: &[String],
    ) {
        let mut payload = Map::new();
        payload.insert("event".into(), json!(event));
        payload.insert("batch_id".into(), json!(batch_id));
        payload.insert("tool_call_ids".into(), json!(tool_call_ids));
        if event == "review_completed" {
            payload.insert("approved_tool_call_ids".into(), json!(approved));
        }
        if Self::emit_event(context, &payload) || event == "review_started" {
            return;
        }
        tracing::warn!(
            "Could not emit the Auto review completion for batch {batch_id}; the client may hold \
             its reviewed tool rows paused until the turn ends"
        );
    }

    /// Python's `_emit_routed_review_event`.
    fn emit_routed_review_event(
        context: &Context,
        batch_id: &str,
        tool_call_ids: &[String],
        resumed: &BTreeSet<String>,
    ) {
        if tool_call_ids.is_empty() {
            return;
        }
        let approved: Vec<String> =
            tool_call_ids.iter().filter(|id| resumed.contains(*id)).cloned().collect();
        Self::emit_review_event(context, "review_completed", batch_id, tool_call_ids, &approved);
    }

    /// Python's `_emit_event_once`.
    fn emit_event_once(
        &self,
        context: &Context,
        scope: &str,
        key: &str,
        payload: Map<String, Value>,
    ) {
        let mut ledger = self.ledger.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(position) = ledger.emitted.iter().position(|(s, _)| s == scope) {
            let entry = ledger.emitted.remove(position);
            ledger.emitted.push(entry);
        } else {
            ledger.emitted.push((scope.to_owned(), BTreeSet::new()));
            ledger.trim();
        }
        let seen = ledger.emitted.iter().any(|(s, keys)| s == scope && keys.contains(key));
        if seen {
            tracing::debug!("Suppressed duplicate Auto mode event {key:?} in scope {scope}");
            return;
        }
        if Self::emit_event(context, &payload)
            && let Some((_, keys)) = ledger.emitted.iter_mut().find(|(s, _)| s == scope)
        {
            keys.insert(key.to_owned());
        }
    }

    /// Python's `_event_scope`.
    fn event_scope(&self, context: &Context, calls: &[&ToolCall]) -> String {
        match trusted_thread_key(context) {
            Some(key) => format!("{key}:{}", batch_id(calls)),
            None => {
                tracing::warn!(
                    "Auto event scope has no trusted thread key; de-duplication is scoped to this \
                     runtime only"
                );
                let id = self.runtime_ids.fetch_add(1, Ordering::Relaxed);
                format!("untrusted-{id:x}:{}", batch_id(calls))
            }
        }
    }

    /// Python's `_create_action_and_config` with the fallback preface.
    fn action_and_config(
        &self,
        call: &ToolCall,
        state: &AgentState,
        context: &Context,
        fallback: bool,
    ) -> Option<(ActionRequest, ReviewConfig)> {
        let config = self.interrupt_on.get(&call.name)?;
        let mut description = match &config.description {
            Some(Description::Dynamic(describe)) => describe(call, state, context),
            Some(Description::Text(text)) => text.clone(),
            None => format!(
                "{DESCRIPTION_PREFIX}\n\nTool: {}\nArgs: {}",
                call.name,
                repr_value(&call.args)
            ),
        };
        if fallback {
            description =
                format!("Auto human fallback: this action needs your review.\n\n{description}");
        }
        Some((
            ActionRequest {
                name: call.name.clone(),
                args: call.args.clone(),
                description: Some(description),
            },
            ReviewConfig {
                action_name: call.name.clone(),
                allowed_decisions: config.allowed_decisions.clone(),
                args_schema: None,
            },
        ))
    }

    /// Python's `_human_review`.
    #[allow(clippy::too_many_arguments)]
    fn human_review(
        &self,
        state: &AgentState,
        context: &Context,
        calls: &[&ToolCall],
        target_ids: &BTreeSet<String>,
        fallback: bool,
        counters: Option<&AutoModeCounters>,
        all_manual_ids: &BTreeSet<String>,
        event_scope: &str,
        fallback_reason: Option<&str>,
        fallback_mode: Option<ApprovalMode>,
    ) -> Result<Reviewed> {
        let mut target_calls: Vec<&ToolCall> =
            calls.iter().copied().filter(|c| target_ids.contains(&c.id)).collect();
        let mut actions = Vec::new();
        let mut reviews = Vec::new();
        for call in &target_calls {
            if let Some((action, review)) = self.action_and_config(call, state, context, fallback) {
                actions.push(action);
                reviews.push(review);
            }
        }
        let lock = || self.ledger.lock().unwrap_or_else(PoisonError::into_inner);
        if actions.is_empty() {
            lock().complete(event_scope);
            return Ok(Reviewed::default());
        }
        lock().pin(event_scope);
        if fallback {
            let reason = fallback_reason.unwrap_or("human approval threshold reached");
            let mut event = Map::new();
            event.insert("event".into(), json!("fallback"));
            event.insert("reason".into(), json!(reason));
            event.insert(
                "consecutive_denials".into(),
                json!(counters.map_or(0, |c| c.consecutive_denials)),
            );
            event.insert(
                "consecutive_unavailable".into(),
                json!(counters.map_or(0, |c| c.consecutive_unavailable)),
            );
            event.insert("total_denials".into(), json!(counters.map_or(0, |c| c.total_denials)));
            if let Some(mode) = fallback_mode {
                event.insert("mode".into(), json!(mode.as_str()));
            }
            let mut key = vec![
                "fallback".to_owned(),
                fallback_mode.map_or("-", |m| m.as_str()).to_owned(),
                reason.to_owned(),
            ];
            key.extend(target_ids.iter().cloned());
            self.emit_event_once(context, event_scope, &key.join("\0"), event);
        }
        let result = (|| -> Result<Reviewed> {
            let response: Value = context
                .interrupt(HitlRequest { action_requests: actions, review_configs: reviews })?;
            let mut decisions = response_decisions(&response)?;
            let switched = decisions
                .iter()
                .any(|d| d.get("type").and_then(Value::as_str) == Some("switch_manual"));
            if switched {
                let manual_calls: Vec<&ToolCall> =
                    calls.iter().copied().filter(|c| all_manual_ids.contains(&c.id)).collect();
                let mut actions = Vec::new();
                let mut reviews = Vec::new();
                for call in &manual_calls {
                    if let Some((action, review)) =
                        self.action_and_config(call, state, context, false)
                    {
                        actions.push(action);
                        reviews.push(review);
                    }
                }
                let response: Value = context
                    .interrupt(HitlRequest { action_requests: actions, review_configs: reviews })?;
                decisions = response_decisions(&response)?;
                target_calls = manual_calls;
                if decisions.len() != target_calls.len() {
                    return Err(Error::InvalidInput(
                        "Human decision count does not match Manual pending calls".into(),
                    ));
                }
            } else if decisions.len() != target_calls.len() {
                return Err(Error::InvalidInput(
                    "Human decision count does not match pending approval calls".into(),
                ));
            }
            let by_id: HashMap<&str, &Value> =
                target_calls.iter().map(|c| c.id.as_str()).zip(decisions.iter()).collect();
            let mut reviewed = Reviewed::default();
            for call in calls {
                let Some(decision) = by_id.get(call.id.as_str()) else { continue };
                let Some(config) = self.interrupt_on.get(&call.name) else { continue };
                let (edit, message) = process_decision(decision, call, config)?;
                if decision.get("type").and_then(Value::as_str) == Some("approve") {
                    reviewed.approved = true;
                }
                if let Some(edit) = edit {
                    reviewed
                        .edits
                        .insert(call.id.clone(), json!({"name": edit.name, "args": edit.args}));
                }
                reviewed.messages.extend(message);
            }
            Ok(reviewed)
        })();
        match &result {
            Err(Error::Interrupted) => {}
            _ => lock().complete(event_scope),
        }
        result
    }

    /// Python's `_validated_plan`.
    fn validated_plan(
        &self,
        state: &AgentState,
        calls: &[&ToolCall],
        thread_key: Option<&str>,
    ) -> Option<AutoDecisionPlan> {
        let raw = state.data.get(AUTO_DECISION_PLAN_STATE_KEY)?;
        let plan = AutoDecisionPlan::from_value(raw)?;
        if plan.phase != "planned" || plan.batch_id != batch_id(calls) {
            return None;
        }
        if thread_key.is_none_or(|key| plan.thread_key != key) {
            return None;
        }
        parse_approval_mode(&plan.mode_at_proposal)?;
        let valid: BTreeSet<&str> = calls.iter().map(|c| c.id.as_str()).collect();
        let expected: BTreeSet<&str> =
            calls.iter().filter(|c| self.is_gated(&c.name)).map(|c| c.id.as_str()).collect();
        let manual: BTreeSet<&str> = plan.manual_gated_ids.iter().map(String::as_str).collect();
        if manual != expected
            || plan
                .pending_result_ids
                .iter()
                .chain(&plan.processed_result_ids)
                .any(|id| !valid.contains(id.as_str()))
        {
            return None;
        }
        let mut decision_ids = Vec::new();
        for decision in &plan.decisions {
            if !expected.contains(decision.tool_call_id.as_str())
                || !DISPOSITIONS.contains(&decision.disposition.as_str())
                || !AUTO_DECISION_CATEGORIES.contains(&decision.category.as_str())
                || decision.reason.chars().count() > REASON_LIMIT
                || !matches!(decision.path.as_str(), "deterministic" | "classifier" | "fallback")
            {
                return None;
            }
            decision_ids.push(decision.tool_call_id.as_str());
        }
        let unique: BTreeSet<&str> = decision_ids.iter().copied().collect();
        if unique.len() != decision_ids.len() {
            return None;
        }
        if plan.mode_at_proposal == "auto" && unique != expected {
            return None;
        }
        if plan.mode_at_proposal != "auto" && !decision_ids.is_empty() {
            return None;
        }
        Some(plan)
    }

    /// Python's `_counter_context`.
    async fn counter_context(
        &self,
        request: &ModelRequest,
        mode: ApprovalMode,
    ) -> Option<(String, AutoModeCounters)> {
        let thread_key = trusted_thread_key(&request.context)?;
        let store = request.context.store();
        let mut counters = read_counters(store, &thread_key, mode).await?;
        let mut changed = false;
        if counters.last_mode != mode.as_str() {
            counters.consecutive_denials = 0;
            counters.consecutive_unavailable = 0;
            counters.last_mode = mode.as_str().to_owned();
            changed = true;
        }
        if let Some(turn) = latest_turn_id(&request.chat.messages)
            && counters.last_turn_id.as_deref() != Some(turn.as_str())
        {
            counters.consecutive_denials = 0;
            counters.last_turn_id = Some(turn);
            changed = true;
        }
        if changed && !write_counters(store, &thread_key, &counters).await {
            return None;
        }
        Some((thread_key, counters))
    }

    /// Python's `_reconcile_routed_plan`.
    async fn reconcile_routed_plan(&self, request: &ModelRequest) {
        let Some(raw) = request.state.data.get(AUTO_DECISION_PLAN_STATE_KEY) else { return };
        if raw.get("phase").and_then(Value::as_str) != Some("routed") {
            return;
        }
        let pending: Option<Vec<&str>> = raw
            .get("pending_result_ids")
            .and_then(Value::as_array)
            .and_then(|ids| ids.iter().map(Value::as_str).collect());
        let Some(pending) = pending else {
            tracing::warn!("Discarding malformed routed Auto decision plan");
            return;
        };
        let terminal: Vec<&ToolMessage> = request
            .chat
            .messages
            .iter()
            .filter_map(|m| match m {
                Message::Tool(tool) if pending.contains(&tool.tool_call_id.as_str()) => Some(tool),
                _ => None,
            })
            .collect();
        if terminal.is_empty() {
            tracing::warn!("Clearing Auto decision plan without terminal tool results");
            return;
        }
        let Some(thread_key) = trusted_thread_key(&request.context) else { return };
        let resolution = live_mode(&request.context).await;
        let store = request.context.store();
        let Some(mut counters) = read_counters(store, &thread_key, resolution.mode).await else {
            return;
        };
        if terminal.iter().any(|m| !m.is_error) {
            counters.consecutive_denials = 0;
        }
        write_counters(store, &thread_key, &counters).await;
    }

    fn plan_response(
        response: langchain::agents::middleware::ModelResponse,
        plan: Option<&AutoDecisionPlan>,
        conversation: Option<&ClassifierConversation>,
    ) -> Result<ExtendedModelResponse> {
        let mut update = AgentUpdate::default()
            .set(AUTO_DECISION_PLAN_STATE_KEY, plan.map(AutoDecisionPlan::to_value))?;
        if let Some(conversation) = conversation {
            update =
                update.with_data(AUTO_CLASSIFIER_CONVERSATION_STATE_KEY, conversation.to_value());
        }
        Ok(ExtendedModelResponse::new(response, update))
    }

    fn tool_known(request: &ModelRequest, name: &str) -> bool {
        request.chat.tools.iter().any(|t| t.name == name)
    }
}

/// The `decisions` of an answer, Python's `response.get("decisions", [])`.
fn response_decisions(response: &Value) -> Result<Vec<Value>> {
    let Some(map) = response.as_object() else {
        return Err(Error::InvalidInput(format!(
            "'{}' object has no attribute 'get'",
            crate::skills::pyjson::type_name(response)
        )));
    };
    Ok(match map.get("decisions") {
        None => Vec::new(),
        Some(Value::Array(items)) => items.clone(),
        Some(other) => vec![other.clone()],
    })
}

/// Python's `str()` of a JSON value.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => repr_value(other),
    }
}

/// Python's `_process_decision` of `HumanInTheLoopMiddleware`: the edit, if
/// any, and the message that stands in for the call's result.
fn process_decision(
    decision: &Value,
    call: &ToolCall,
    config: &InterruptOnConfig,
) -> Result<(Option<Action>, Option<ToolMessage>)> {
    let Some(kind) = decision.as_object().and_then(|d| d.get("type")) else {
        return Err(Error::InvalidInput(repr_str("type")));
    };
    let kind = match kind.as_str() {
        Some("approve") => Some(DecisionKind::Approve),
        Some("edit") => Some(DecisionKind::Edit),
        Some("reject") => Some(DecisionKind::Reject),
        Some("respond") => Some(DecisionKind::Respond),
        _ => None,
    };
    let allowed = &config.allowed_decisions;
    let Some(kind) = kind.filter(|k| allowed.contains(k)) else {
        let names: Vec<&str> = allowed.iter().map(|k| k.as_str()).collect();
        let type_text = match decision.get("type") {
            None | Some(Value::Null) => "None".to_owned(),
            Some(other) => python_str(other),
        };
        return Err(Error::InvalidInput(format!(
            "Unexpected human decision: {}. Decision type '{type_text}' is not allowed for tool \
             '{}'. Expected one of {} based on the tool's configuration.",
            repr_value(decision),
            call.name,
            repr_str_list(&names)
        )));
    };
    let truthy = langchain_core::utils::python::truthy;
    let message = |content: String, is_error: bool, kind: DecisionKind| {
        let mut message =
            ToolMessage { is_error, ..ToolMessage::new(&call.id, &call.name, content) };
        message.additional_kwargs.insert("lc_source".into(), json!("hitl_interrupt_decision"));
        message.additional_kwargs.insert("lc_data".into(), json!({"decision": kind.as_str()}));
        message
    };
    Ok(match kind {
        DecisionKind::Approve => (None, None),
        DecisionKind::Edit => {
            let action = decision
                .get("edited_action")
                .ok_or_else(|| Error::InvalidInput(repr_str("edited_action")))?;
            let action: Action = serde_json::from_value(action.clone())
                .map_err(|e| Error::InvalidInput(format!("invalid `edited_action`: {e}")))?;
            (Some(action), None)
        }
        DecisionKind::Reject => {
            let reason = decision.get("message").filter(|m| truthy(m)).map(python_str);
            let content = match reason {
                Some(reason) => {
                    format!("User rejected the tool call for `{}` with reason: {reason}", call.name)
                }
                None => format!(
                    "User rejected the tool call for `{}` with id {}. The tool was not executed. \
                     Do not retry this tool call unless the user explicitly requests it.",
                    call.name, call.id
                ),
            };
            (None, Some(message(content, true, kind)))
        }
        DecisionKind::Respond => {
            let text =
                decision.get("message").ok_or_else(|| Error::InvalidInput(repr_str("message")))?;
            let text = match text {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            };
            (None, Some(message(text, false, kind)))
        }
    })
}

/// Python's capped exponential backoff with jitter (`_compute_backoff_delay`).
fn backoff(attempt: u32) -> f64 {
    let delay = (0.2 * 2_f64.powi(i32::try_from(attempt).unwrap_or(i32::MAX))).min(10.0);
    let mut byte = [0_u8; 1];
    let _ = getrandom::fill(&mut byte);
    let jitter = delay * 0.1 * (f64::from(byte[0]) / 127.5 - 1.0);
    (delay + jitter).max(0.0)
}

fn is_same_tool(tool: Option<&Arc<dyn AgentTool>>, ours: *const ()) -> bool {
    tool.is_some_and(|t| Arc::as_ptr(t).cast::<()>() == ours)
}

#[async_trait]
impl Middleware for AutoModeHitl {
    fn name(&self) -> String {
        "HumanInTheLoopMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_after_model().with_wrap_tool_call()
    }

    fn can_jump_to(&self, _: HookKind) -> Vec<Jump> {
        Vec::new()
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(vec![
            Arc::clone(&self.create_tool) as Arc<dyn AgentTool>,
            Arc::clone(&self.delete_tool) as Arc<dyn AgentTool>,
        ])
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        let schema = json!({
            "type": "object",
            "properties": {
                EDITED_TOOL_CALLS_KEY: {"type": "object"},
                AUTO_DECISION_PLAN_STATE_KEY: {"type": "object"},
                AUTO_CLASSIFIER_CONVERSATION_STATE_KEY: {"type": "object"},
                TEMP_ARTIFACT_STATE_KEY: {"type": "object"},
            },
        });
        Ok(Some(
            StateSchema::from_json_schema(schema)?
                .private(EDITED_TOOL_CALLS_KEY)
                .private(AUTO_DECISION_PLAN_STATE_KEY)
                .private(AUTO_CLASSIFIER_CONVERSATION_STATE_KEY)
                .private(TEMP_ARTIFACT_STATE_KEY),
        ))
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        // Python's `_managed_temp_rejection`.
        let name = request.call.name.as_str();
        let ours = match name {
            "create_temp_artifact" => Some(Arc::as_ptr(&self.create_tool).cast::<()>()),
            "delete_temp_artifact" => Some(Arc::as_ptr(&self.delete_tool).cast::<()>()),
            _ => None,
        };
        if let Some(ours) = ours
            && !is_same_tool(request.tool.as_ref(), ours)
        {
            return Ok(ToolOutput::error(
                "Denied a tool-name collision with dcode's managed temporary artifact tools.",
            ));
        }
        let rejection = {
            let call = request.call.clone();
            let root = self.worktree_root.clone();
            let state = Arc::clone(&request.state);
            tokio::task::spawn_blocking(move || {
                managed_path_rejection(&call.name, &call.args, &root, &state)
            })
            .await
            .map_err(|e| Error::InvalidInput(e.to_string()))?
        };
        if let Some(text) = rejection {
            return Ok(ToolOutput::error(text));
        }
        self.inner.wrap_tool_call(request, next).await
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        self.reconcile_routed_plan(&request).await;
        let response = next.call(request.clone()).await?;
        let resolution = live_mode(&request.context).await;
        let (mode_tags, mode_metadata) = approval_mode_telemetry(&request.context, resolution);
        let Some(reply) = response.reply().cloned() else {
            return Self::plan_response(response, None, None);
        };
        let calls: Vec<&ToolCall> = reply.tool_calls().collect();
        if calls.is_empty() {
            return Self::plan_response(response, None, None);
        }
        let gated: Vec<&ToolCall> =
            calls.iter().copied().filter(|c| self.is_gated(&c.name)).collect();
        let mode = resolution.mode;
        if mode == ApprovalMode::Auto {
            require_ids(&calls)?;
            let unique: BTreeSet<&str> = calls.iter().map(|c| c.id.as_str()).collect();
            if unique.len() != calls.len() {
                return Err(Error::InvalidInput(
                    "Auto mode rejects action batches with duplicate tool-call IDs".into(),
                ));
            }
        }
        require_ids(&calls)?;
        let thread_key = trusted_thread_key(&request.context).unwrap_or_default();
        let batch = batch_id(&calls);
        let client_auto = context_str(&request.context, "approval_mode").as_deref() == Some("auto");
        let mut plan = AutoDecisionPlan {
            batch_id: batch.clone(),
            thread_key: thread_key.clone(),
            mode_at_proposal: mode.as_str().to_owned(),
            effective_approval_mode: Some(mode.as_str().to_owned()),
            approval_mode_tags: mode_tags,
            approval_mode_metadata: mode_metadata,
            phase: "planned".into(),
            manual_gated_ids: gated.iter().map(|c| c.id.clone()).collect(),
            decisions: Vec::new(),
            pending_result_ids: Vec::new(),
            processed_result_ids: Vec::new(),
            counters_applied: false,
            fallback_reason: (resolution.unavailable && client_auto)
                .then(|| "approval_mode_unavailable".to_owned()),
            review_tool_call_ids: Vec::new(),
        };
        let counter_context = self.counter_context(&request, mode).await;
        if mode != ApprovalMode::Auto || gated.is_empty() {
            return Self::plan_response(response, Some(&plan), None);
        }

        let mut review_calls: Vec<&ToolCall> = Vec::new();
        let mut dispositions: BTreeMap<String, String> = BTreeMap::new();
        let mut compaction_seen = false;
        let other_policy = "other_policy";
        for call in &gated {
            let known = Self::tool_known(&request, &call.name);
            let trusted_compaction = call.name == "compact_conversation"
                && known
                && self.settings.trusted_compaction_tool.as_ref().is_some_and(|trusted| {
                    request.chat.tools.iter().find(|t| t.name == call.name) == Some(trusted)
                });
            if WRITE_PATH_TOOLS.contains(&call.name.as_str()) {
                let root = self.worktree_root.clone();
                let raw = call.args.get("file_path").and_then(Value::as_str).map(str::to_owned);
                let unresolvable = tokio::task::spawn_blocking(move || {
                    unresolvable_write_path_reason(&root, raw.as_deref())
                })
                .await
                .unwrap_or(None);
                if let Some(reason) = unresolvable {
                    dispositions.insert(call.id.clone(), "deny".into());
                    plan.decisions.push(PlannedDecision::new(
                        &call.id,
                        "policy_deny",
                        other_policy,
                        reason,
                        "deterministic",
                    ));
                    continue;
                }
            }
            if trusted_compaction && compaction_seen {
                dispositions.insert(call.id.clone(), "deny".into());
                plan.decisions.push(PlannedDecision::new(
                    &call.id,
                    "policy_deny",
                    other_policy,
                    "Only one conversation compaction may run in an action batch.",
                    "deterministic",
                ));
                continue;
            }
            let allowed = {
                let root = self.worktree_root.clone();
                let call_owned = (*call).clone();
                let metadata =
                    if known { self.settings.mcp_metadata.get(&call.name).cloned() } else { None };
                let allow_list = self.settings.shell_allow_list.clone();
                tokio::task::spawn_blocking(move || {
                    deterministic_allow(
                        &root,
                        &call_owned,
                        metadata.as_ref(),
                        known,
                        &allow_list,
                        trusted_compaction,
                    )
                })
                .await
                .unwrap_or(false)
            };
            if allowed {
                compaction_seen = compaction_seen || trusted_compaction;
                dispositions.insert(call.id.clone(), "allow".into());
                plan.decisions.push(PlannedDecision::new(
                    &call.id,
                    "deterministic_allow",
                    other_policy,
                    "",
                    "deterministic",
                ));
            } else {
                dispositions.insert(call.id.clone(), "review".into());
                review_calls.push(call);
            }
        }

        let Some((thread_key, mut counters)) = counter_context else {
            plan.fallback_reason = Some("control_state_unavailable".into());
            let (tags, metadata) = fallback_telemetry("control_state_unavailable");
            let mut all: BTreeSet<String> = plan.approval_mode_tags.drain(..).collect();
            all.extend(tags);
            plan.approval_mode_tags = all.into_iter().collect();
            plan.approval_mode_metadata.extend(metadata);
            for call in &review_calls {
                plan.decisions.push(PlannedDecision::new(
                    &call.id,
                    "require_human",
                    "trust_boundary",
                    "Auto control state was unavailable; human approval is required.",
                    "fallback",
                ));
            }
            return Self::plan_response(response, Some(&plan), None);
        };
        if review_calls.is_empty() {
            tracing::debug!(
                "Auto decision mode=auto model={} tools={} path=deterministic",
                request.model.model_name(),
                gated.len()
            );
            return Self::plan_response(response, Some(&plan), None);
        }
        if counters.last_batch_id.as_deref() == Some(batch.as_str()) {
            plan.fallback_reason = Some("repeated_batch".into());
            for call in &review_calls {
                plan.decisions.push(PlannedDecision::new(
                    &call.id,
                    "require_human",
                    other_policy,
                    "Auto already processed this action batch; human approval is required.",
                    "fallback",
                ));
            }
            return Self::plan_response(response, Some(&plan), None);
        }
        if counters.consecutive_denials >= CONSECUTIVE_DENIAL_FALLBACK {
            plan.fallback_reason = Some("consecutive_policy_denials".into());
        } else if counters.consecutive_unavailable >= CONSECUTIVE_UNAVAILABLE_FALLBACK {
            plan.fallback_reason = Some("classifier_unavailable".into());
        }
        if plan.fallback_reason.is_some() {
            for call in &review_calls {
                plan.decisions.push(PlannedDecision::new(
                    &call.id,
                    "require_human",
                    other_policy,
                    "Auto reached its human-fallback threshold.",
                    "fallback",
                ));
            }
            return Self::plan_response(response, Some(&plan), None);
        }

        let review_ids: Vec<String> = review_calls.iter().map(|c| c.id.clone()).collect();
        plan.review_tool_call_ids.clone_from(&review_ids);
        Self::emit_review_event(&request.context, "review_started", &batch, &review_ids, &[]);
        // Python's `except BaseException`: a batch that dies before final
        // routing completes its review with nothing approved.
        let mut guard = CompletionGuard {
            context: request.context.clone(),
            batch_id: batch.clone(),
            tool_call_ids: review_ids.clone(),
            armed: true,
        };
        let started = Instant::now();
        let store = request.context.store();
        let reviewed = self.review_batch(&request, &review_calls, &calls, &dispositions).await;
        let latency_ms = started.elapsed().as_millis();
        let (verdicts, conversation) = match reviewed {
            Ok(result) => result,
            Err(error) => {
                let config_fault = match &error {
                    ReviewError::ModelUnavailable(spec) => Some(spec.clone()),
                    _ => None,
                };
                let label = self.classifier_spec(&request.context);
                let model_name = label.is_none().then(|| request.model.model_name().to_owned());
                if config_fault.is_none()
                    && let Some(label) = &label
                {
                    self.models.evict(label);
                }
                let latched = config_fault.is_some()
                    && counters.classifier_config_failed_spec == config_fault;
                if let Some(spec) = &config_fault {
                    counters.classifier_config_failed_spec = Some(spec.clone());
                } else {
                    counters.consecutive_unavailable += 1;
                }
                counters.last_batch_id = Some(batch.clone());
                let saved = write_counters(store, &thread_key, &counters).await;
                if !saved {
                    plan.fallback_reason = Some("control_state_unavailable".into());
                }
                let detail = self.sanitize(&format!("{}: {}", error.type_name(), error.message()));
                let reason = self.sanitize(&classifier_unavailable_reason(
                    &error,
                    self.settings.classifier_timeout_seconds,
                    model_name.as_deref(),
                    label.as_deref(),
                ));
                let unavailable_reason = self.sanitize(&format!(
                    "Auto control state was unavailable ({reason}); human approval is required."
                ));
                let latched_reason = self.sanitize(&format!(
                    "{reason}; Auto asks for approval until it is fixed. Switch it with `/auto \
                     model <provider:model>`."
                ));
                let (disposition, decision_reason, path) = if !saved {
                    ("require_human", unavailable_reason, "fallback")
                } else if latched {
                    plan.fallback_reason = Some(latched_reason.clone());
                    ("require_human", latched_reason, "fallback")
                } else {
                    ("classifier_unavailable", reason, "classifier")
                };
                for call in &review_calls {
                    plan.decisions.push(PlannedDecision::new(
                        &call.id,
                        disposition,
                        other_policy,
                        decision_reason.clone(),
                        path,
                    ));
                }
                plan.counters_applied = true;
                tracing::info!(
                    "Auto decision mode=auto model={} classifier_model={} tools={} \
                     path=classifier decision=unavailable latency_ms={latency_ms} error={detail}",
                    request.model.model_name(),
                    self.classifier_label(&request.context),
                    review_calls.len()
                );
                let result = Self::plan_response(response, Some(&plan), None);
                guard.armed = result.is_err();
                return result;
            }
        };
        counters.consecutive_unavailable = 0;
        counters.classifier_config_failed_spec = None;
        let by_id: HashMap<String, Verdict> = verdicts.into_iter().collect();
        for call in &review_calls {
            let Some(verdict) = by_id.get(&call.id) else { continue };
            if verdict.decision == "allow" {
                plan.decisions.push(PlannedDecision::new(
                    &call.id,
                    "classifier_allow",
                    &verdict.category,
                    "",
                    "classifier",
                ));
                plan.pending_result_ids.push(call.id.clone());
                continue;
            }
            counters.consecutive_denials += 1;
            counters.total_denials += 1;
            let mut disposition = "policy_deny";
            if counters.total_denials >= TOTAL_DENIAL_FALLBACK {
                disposition = "require_human";
                plan.fallback_reason = Some("total_policy_denials".into());
            }
            plan.decisions.push(PlannedDecision::new(
                &call.id,
                disposition,
                &verdict.category,
                self.sanitize(&verdict.reason),
                "classifier",
            ));
        }
        counters.last_batch_id = Some(batch.clone());
        if !write_counters(store, &thread_key, &counters).await {
            for decision in &mut plan.decisions {
                if decision.path == "classifier" {
                    decision.disposition = "require_human".into();
                    decision.reason =
                        "Auto could not persist its decision counters; human approval is required."
                            .into();
                }
            }
            plan.fallback_reason = Some("control_state_unavailable".into());
        }
        plan.counters_applied = true;
        tracing::info!(
            "Auto decision mode=auto model={} classifier_model={} tools={} path=classifier \
             decision=valid latency_ms={latency_ms}",
            request.model.model_name(),
            self.classifier_label(&request.context),
            review_calls.len()
        );
        let result = Self::plan_response(response, Some(&plan), Some(&conversation));
        guard.armed = result.is_err();
        result
    }

    async fn after_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let stale_edits = state
            .data
            .get(EDITED_TOOL_CALLS_KEY)
            .is_some_and(|edits| edits.as_object().is_some_and(|map| !map.is_empty()));
        let clear = || {
            let hook = Hook::default().set(AUTO_DECISION_PLAN_STATE_KEY, Option::<Value>::None)?;
            if stale_edits { hook.set(EDITED_TOOL_CALLS_KEY, Map::new()) } else { Ok(hook) }
        };
        let Some(reply) = state.last_reply() else { return clear() };
        let calls: Vec<&ToolCall> = reply.tool_calls().collect();
        if calls.is_empty() {
            return clear();
        }
        require_ids(&calls)?;
        let hook_permissions: BTreeMap<String, &'static str> = calls
            .iter()
            .filter_map(|c| hook_permission_behavior(state, &c.id).map(|b| (c.id.clone(), b)))
            .collect();
        let hook_bypass: BTreeSet<String> = hook_permissions.keys().cloned().collect();
        let hook_allow: BTreeSet<String> = hook_permissions
            .iter()
            .filter(|(_, b)| **b == "allow")
            .map(|(id, _)| id.clone())
            .collect();
        let valid: BTreeSet<String> = calls.iter().map(|c| c.id.clone()).collect();
        let review_ids = review_tool_call_ids(state.data.get(AUTO_DECISION_PLAN_STATE_KEY), &valid);
        let batch = batch_id(&calls);
        let thread_key = trusted_thread_key(context);
        let event_scope = self.event_scope(context, &calls);
        let plan = self.validated_plan(state, &calls, thread_key.as_deref());
        let current = live_mode(context).await;
        let mut current_mode = current.mode;
        let current_unavailable = current.unavailable;
        let manual_ids: BTreeSet<String> = calls
            .iter()
            .filter(|c| self.is_gated(&c.name) && !hook_bypass.contains(&c.id))
            .map(|c| c.id.clone())
            .collect();
        let finish = |reviewed: Reviewed, mut extra: Vec<ToolMessage>| -> Result<Hook> {
            extra.extend(reviewed.messages);
            Hook::from(AgentUpdate::messages(extra.into_iter().map(Message::Tool).collect()))
                .set(EDITED_TOOL_CALLS_KEY, reviewed.edits)?
                .set(AUTO_DECISION_PLAN_STATE_KEY, Option::<Value>::None)
        };

        let Some(plan) = plan else {
            Self::emit_routed_review_event(context, &batch, &review_ids, &hook_allow);
            if manual_ids.is_empty() {
                return clear();
            }
            tracing::warn!("Auto decision plan was missing or invalid; routing to Manual");
            let client_auto = context_str(context, "approval_mode").as_deref() == Some("auto");
            let manual_fallback =
                current_mode == ApprovalMode::Auto || (current_unavailable && client_auto);
            let reason = manual_fallback
                .then_some("Auto decision state was invalid; using Manual approval.");
            let reviewed = self.human_review(
                state,
                context,
                &calls,
                &manual_ids,
                manual_fallback,
                None,
                &manual_ids,
                &event_scope,
                reason,
                manual_fallback.then_some(ApprovalMode::Manual),
            )?;
            return finish(reviewed, Vec::new());
        };

        let proposal_mode = coerce_approval_mode(Some(&json!(plan.mode_at_proposal)));
        let store = context.store();
        let mut counters = match &thread_key {
            Some(key) => read_counters(store, key, current_mode).await,
            None => None,
        };
        if let Some(c) = &mut counters
            && c.last_mode != current_mode.as_str()
        {
            c.consecutive_denials = 0;
            c.consecutive_unavailable = 0;
            c.last_mode = current_mode.as_str().to_owned();
            let saved = match &thread_key {
                Some(key) => write_counters(store, key, c).await,
                None => false,
            };
            if !saved {
                current_mode = ApprovalMode::Manual;
            }
        }

        if proposal_mode == ApprovalMode::Manual || current_mode == ApprovalMode::Manual {
            Self::emit_routed_review_event(context, &batch, &review_ids, &hook_allow);
            let targets: BTreeSet<String> = plan
                .manual_gated_ids
                .iter()
                .filter(|id| !hook_bypass.contains(*id))
                .cloned()
                .collect();
            if targets.is_empty() {
                return clear();
            }
            let manual_fallback = matches!(
                plan.fallback_reason.as_deref(),
                Some("approval_mode_unavailable" | "control_state_unavailable")
            ) || (current_unavailable && proposal_mode == ApprovalMode::Auto);
            let reason = manual_fallback
                .then_some("Auto control state was unavailable; using Manual approval.");
            let reviewed = self.human_review(
                state,
                context,
                &calls,
                &targets,
                manual_fallback,
                counters.as_ref(),
                &manual_ids,
                &event_scope,
                reason,
                manual_fallback.then_some(ApprovalMode::Manual),
            )?;
            return finish(reviewed, Vec::new());
        }
        if proposal_mode == ApprovalMode::Yolo || current_mode == ApprovalMode::Yolo {
            let denied: BTreeSet<String> = hook_permissions
                .iter()
                .filter(|(_, b)| **b == "deny")
                .map(|(id, _)| id.clone())
                .collect();
            let resumed: BTreeSet<String> = valid.difference(&denied).cloned().collect();
            Self::emit_routed_review_event(context, &batch, &review_ids, &resumed);
            return clear();
        }

        let decision_by_id: BTreeMap<String, PlannedDecision> = plan
            .decisions
            .iter()
            .filter(|d| !hook_bypass.contains(&d.tool_call_id))
            .map(|d| (d.tool_call_id.clone(), d.clone()))
            .collect();
        let human_ids: BTreeSet<String> = decision_by_id
            .iter()
            .filter(|(_, d)| d.disposition == "require_human")
            .map(|(id, _)| id.clone())
            .collect();
        let mut resumed = hook_allow.clone();
        resumed.extend(
            decision_by_id
                .iter()
                .filter(|(_, d)| d.disposition == "classifier_allow")
                .map(|(id, _)| id.clone()),
        );
        Self::emit_routed_review_event(context, &batch, &review_ids, &resumed);
        if !human_ids.is_empty() {
            self.ledger.lock().unwrap_or_else(PoisonError::into_inner).pin(&event_scope);
        }
        let mut denied_messages = Vec::new();
        for call in &calls {
            let Some(decision) = decision_by_id.get(&call.id) else { continue };
            if !matches!(decision.disposition.as_str(), "policy_deny" | "classifier_unavailable") {
                continue;
            }
            let unavailable = decision.disposition == "classifier_unavailable";
            let label = if unavailable {
                "classifier unavailable".to_owned()
            } else {
                decision.category.clone()
            };
            let mut message = ToolMessage {
                is_error: true,
                ..ToolMessage::new(
                    &call.id,
                    &call.name,
                    format!("Auto denied [{label}]: {}", decision.reason),
                )
            };
            message.additional_kwargs.insert(AUTO_DENIED_METADATA_KEY.into(), json!(true));
            denied_messages.push(message);
            let kind = if unavailable { "unavailable" } else { "denial" };
            let mut payload = Map::new();
            payload.insert("event".into(), json!(kind));
            payload.insert("category".into(), json!(label));
            payload.insert("reason".into(), json!(decision.reason));
            self.emit_event_once(
                context,
                &event_scope,
                &[kind, label.as_str(), decision.reason.as_str()].join("\0"),
                payload,
            );
        }

        let mut reviewed = Reviewed::default();
        if !human_ids.is_empty() {
            let manual_fallback =
                plan.fallback_reason.as_deref() == Some("control_state_unavailable");
            let fallback_reason = if manual_fallback {
                Some("Auto control state was unavailable; using Manual approval.".to_owned())
            } else {
                plan.fallback_reason
                    .clone()
                    .filter(|raw| !FALLBACK_REASON_CODES.contains(&raw.as_str()))
            };
            reviewed = self.human_review(
                state,
                context,
                &calls,
                &human_ids,
                true,
                counters.as_ref(),
                &manual_ids,
                &event_scope,
                fallback_reason.as_deref(),
                manual_fallback.then_some(ApprovalMode::Manual),
            )?;
        }
        if reviewed.approved
            && let (Some(c), Some(key)) = (&mut counters, &thread_key)
        {
            c.consecutive_denials = 0;
            c.consecutive_unavailable = 0;
            write_counters(store, key, c).await;
        }
        let terminal: BTreeSet<String> = denied_messages
            .iter()
            .chain(&reviewed.messages)
            .map(|m| m.tool_call_id.clone())
            .collect();
        let pending: Vec<String> =
            plan.pending_result_ids.iter().filter(|id| !terminal.contains(*id)).cloned().collect();
        let next_plan = (!pending.is_empty()).then(|| AutoDecisionPlan {
            phase: "routed".into(),
            decisions: Vec::new(),
            pending_result_ids: pending,
            processed_result_ids: Vec::new(),
            ..plan.clone()
        });
        let mut messages = denied_messages;
        messages.extend(reviewed.messages);
        Hook::from(AgentUpdate::messages(messages.into_iter().map(Message::Tool).collect()))
            .set(EDITED_TOOL_CALLS_KEY, reviewed.edits)?
            .set(AUTO_DECISION_PLAN_STATE_KEY, next_plan.map(|p| p.to_value()))
    }
}

/// The view of a run context, for tests.
pub fn context_view(context: &Context) -> ContextView {
    ContextView::of(context)
}

/// Whether `path` is inside the worktree, for tests.
pub fn worktree_contains(root: &Path, path: &Path) -> bool {
    super::rules::is_within(root, path)
}
