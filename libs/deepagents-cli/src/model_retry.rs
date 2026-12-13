//! Model-node retry for the coding agent, Python's `model_retry` module:
//! `CodeModelRetryMiddleware` with its `model_attempt` / `model_retry`
//! stream events, the retry policy (which errors are transient, the backoff
//! curve, the interactive delay budget), and the `[retries]` configuration
//! that sets the budget and turns the provider's own retry loop off.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Mutex, PoisonError};

use async_trait::async_trait;
use langchain::agents::middleware::{
    ExtendedModelResponse, Hooks, Middleware, ModelRequest, NextModel,
};
use langchain::language_models::ChatModel;
use serde_json::{Map, Value, json};

/// Python's `DEFAULT_MODEL_RETRIES`.
pub const DEFAULT_MODEL_RETRIES: u32 = 5;

const INITIAL_DELAY_SECONDS: f64 = 0.2;
const BACKOFF_FACTOR: f64 = 2.0;
const MAX_DELAY_SECONDS: f64 = 10.0;
const MAX_RETRY_AFTER_SECONDS: f64 = 60.0;
const JITTER_FRACTION: f64 = 0.1;
/// Python's `_MAX_INTERACTIVE_TOTAL_DELAY_SECONDS`.
const MAX_INTERACTIVE_TOTAL_DELAY_SECONDS: f64 = 60.0;
/// Python's `RETRY_BOUNDARY_LINE`: the rule printed between a failed
/// attempt's partial output and its replay.
pub const RETRY_BOUNDARY_LINE: &str =
    "--- connection dropped; the output above is incomplete — retrying ---";
/// Python's `_RETRY_STATUS_FALLBACK`.
pub const RETRY_STATUS_FALLBACK: &str = "Retrying model request";
/// Python's `RETRY_MARKER_FALLBACK`.
pub const RETRY_MARKER_FALLBACK: &str =
    "Connection dropped; the partial response above is incomplete. Retrying.";
const CALL_ID_MAX_LENGTH: usize = 64;
/// Python's `GroqToolLimitError` message.
pub const GROQ_TOOL_LIMIT_MESSAGE: &str = "Groq supports at most 128 tools per request. Disable \
                                           some MCP tools or switch to a model/provider with a \
                                           higher tool limit.";

/// Python's `RETRY_PARAM_BY_PROVIDER`: the kwarg naming each provider's own
/// retry count; `None` when the integration has none.
pub const RETRY_PARAM_BY_PROVIDER: [(&str, Option<&str>); 23] = [
    ("anthropic", Some("max_retries")),
    ("azure_openai", Some("max_retries")),
    ("baseten", Some("max_retries")),
    ("bedrock", Some("max_retries")),
    ("deepseek", Some("max_retries")),
    ("fireworks", Some("max_retries")),
    ("google_anthropic_vertex", Some("max_retries")),
    ("google_genai", Some("max_retries")),
    ("google_vertexai", Some("max_retries")),
    ("groq", Some("max_retries")),
    ("litellm", Some("max_retries")),
    ("meta", Some("max_retries")),
    ("mistralai", Some("max_retries")),
    ("openai", Some("max_retries")),
    ("openai_codex", Some("max_retries")),
    ("openrouter", Some("max_retries")),
    ("perplexity", Some("max_retries")),
    ("together", Some("max_retries")),
    ("xai", Some("max_retries")),
    ("huggingface", None),
    ("ibm", None),
    ("nvidia", None),
    ("ollama", None),
];

/// Python's `RETRY_DISABLE_VALUE_BY_PROVIDER` (others disable with `0`).
const RETRY_DISABLE_VALUE_BY_PROVIDER: [(&str, i64); 1] = [("google_genai", 1)];

const PYTHON_KEYWORDS: [&str; 35] = [
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
    "with", "yield",
];

// ----- [retries] ----------------------------------------------------------------

/// Python's `_ProviderRetryConfig`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProviderRetryConfig {
    /// `[retries.<provider>].max_retries`.
    pub max_retries: Option<u32>,
    /// `[retries.<provider>].param`.
    pub param: Option<String>,
}

/// Python's `_RetryConfig`: the validated `[retries]` table and its
/// diagnostics.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RetryConfig {
    /// `[retries].max_retries`.
    pub max_retries: Option<u32>,
    /// `[retries.<provider>]` tables.
    pub providers: BTreeMap<String, ProviderRetryConfig>,
    /// User-facing diagnostics.
    pub warnings: Vec<String>,
}

fn repr(value: &Value) -> String {
    crate::mcp::config::py_repr_value(value)
}

/// Python's `_coerce_max_retries`.
fn coerce_max_retries(raw: &Value, source: &str) -> (Option<u32>, Option<String>) {
    match raw {
        Value::Number(n) if n.is_u64() => {
            (Some(n.as_u64().map_or(u32::MAX, |v| u32::try_from(v).unwrap_or(u32::MAX))), None)
        }
        _ => (
            None,
            Some(format!("Ignoring {source}={} in config.toml (expected int >= 0)", repr(raw))),
        ),
    }
}

/// Python's `str.isidentifier() and not keyword.iskeyword(...)`.
fn is_python_identifier(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else { return false };
    (first == '_' || first.is_alphabetic())
        && chars.all(|c| c == '_' || c.is_alphanumeric())
        && !PYTHON_KEYWORDS.contains(&text)
}

/// Python's `_coerce_retry_param`.
fn coerce_retry_param(raw: &Value, source: &str) -> (Option<String>, Option<String>) {
    match raw {
        Value::String(text) if is_python_identifier(text) => (Some(text.clone()), None),
        _ => (
            None,
            Some(format!(
                "Ignoring {source}={} in config.toml (expected Python identifier string)",
                repr(raw)
            )),
        ),
    }
}

impl RetryConfig {
    /// Python's `_read_retry_config` over a parsed `config.toml`.
    pub fn from_document(document: &Value) -> Self {
        let Some(section) = document.get("retries").and_then(Value::as_object) else {
            return Self::default();
        };
        let mut known: HashSet<String> = crate::model::PROVIDER_API_KEY_ENV
            .iter()
            .map(|(p, _)| (*p).to_owned())
            .chain(crate::model::NO_AUTH_REQUIRED_PROVIDERS.iter().map(|p| (*p).to_owned()))
            .chain(crate::model::IMPLICIT_AUTH_PROVIDERS.iter().map(|p| (*p).to_owned()))
            .chain(RETRY_PARAM_BY_PROVIDER.iter().map(|(p, _)| (*p).to_owned()))
            .collect();
        if let Some(providers) =
            document.get("models").and_then(|m| m.get("providers")).and_then(Value::as_object)
        {
            known.extend(providers.keys().cloned());
        }
        Self::parse(section, Some(&known))
    }

    /// Python's `_parse_retry_config`.
    pub fn parse(section: &Map<String, Value>, known: Option<&HashSet<String>>) -> Self {
        let mut config = Self::default();
        if section.is_empty() {
            return config;
        }
        if let Some(raw) = section.get("max_retries") {
            let (value, warning) = coerce_max_retries(raw, "[retries].max_retries");
            config.max_retries = value;
            config.warnings.extend(warning);
        }
        for (provider, raw) in section {
            if provider == "max_retries" {
                continue;
            }
            let Some(table) = raw.as_object() else {
                config
                    .warnings
                    .push(format!("Ignoring [retries].{provider}={} in config.toml", repr(raw)));
                continue;
            };
            if known.is_some_and(|k| !k.contains(provider)) && !table.contains_key("param") {
                config.warnings.push(format!(
                    "[retries.{provider}] in config.toml names an unrecognized provider; it \
                     applies only if {} is the provider dcode builds",
                    crate::paths::py_repr(provider)
                ));
            }
            for (key, value) in table {
                if key != "max_retries" && key != "param" {
                    config.warnings.push(format!(
                        "Ignoring [retries.{provider}].{key}={} in config.toml",
                        repr(value)
                    ));
                }
            }
            let mut entry = ProviderRetryConfig::default();
            if let Some(raw) = table.get("max_retries") {
                let source = format!("[retries.{provider}].max_retries");
                let (value, warning) = coerce_max_retries(raw, &source);
                entry.max_retries = value;
                config.warnings.extend(warning);
            }
            if let Some(raw) = table.get("param") {
                let source = format!("[retries.{provider}].param");
                let (value, warning) = coerce_retry_param(raw, &source);
                entry.param = value;
                config.warnings.extend(warning);
            }
            config.providers.insert(provider.clone(), entry);
        }
        config
    }

    /// Python's `_resolve_config_retry_count`.
    pub fn config_retry_count(&self, provider: &str) -> Option<u32> {
        self.providers.get(provider).and_then(|p| p.max_retries).or(self.max_retries)
    }

    /// Python's `_resolve_model_retries_from_section`: `--max-retries`,
    /// then `[retries.<provider>]`, then `[retries]`, then the default.
    pub fn model_retries(&self, provider: &str, cli_max_retries: Option<u32>) -> u32 {
        cli_max_retries
            .or_else(|| self.config_retry_count(provider))
            .unwrap_or(DEFAULT_MODEL_RETRIES)
    }

    /// Python's `_resolve_retry_param`.
    pub fn retry_param(&self, provider: &str, kwargs: &Map<String, Value>) -> Option<String> {
        let configured = self.providers.get(provider).and_then(|p| p.param.clone());
        configured
            .or_else(|| {
                RETRY_PARAM_BY_PROVIDER
                    .iter()
                    .find(|(p, _)| *p == provider)
                    .and_then(|(_, param)| param.map(str::to_owned))
            })
            .or_else(|| kwargs.contains_key("max_retries").then(|| "max_retries".to_owned()))
    }
}

static WARNED_UNKNOWN_RETRY_PROVIDERS: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// Python's `_provider_retry_disable_kwargs` applied to `kwargs`: forces the
/// provider's own retry loop off, since the model-node middleware owns the
/// budget.
pub fn disable_provider_retries(
    config: &RetryConfig,
    provider: &str,
    kwargs: &mut Map<String, Value>,
) {
    let Some(param) = config.retry_param(provider, kwargs) else {
        if RETRY_PARAM_BY_PROVIDER.iter().any(|(p, _)| *p == provider) {
            return;
        }
        let mut warned =
            WARNED_UNKNOWN_RETRY_PROVIDERS.lock().unwrap_or_else(PoisonError::into_inner);
        if warned.get_or_insert_with(HashSet::new).insert(provider.to_owned()) {
            tracing::warn!(
                "No retry-disable kwarg known for provider {}, so its own SDK retries stay \
                 active and may multiply dcode's retry attempts. Set [retries.{provider}].param \
                 in config.toml to name the provider's retry-count kwarg.",
                crate::paths::py_repr(provider)
            );
        }
        return;
    };
    let disable =
        RETRY_DISABLE_VALUE_BY_PROVIDER.iter().find(|(p, _)| *p == provider).map_or(0, |(_, v)| *v);
    if let Some(Value::Number(existing)) = kwargs.get(&param)
        && let Some(existing) = existing.as_i64()
        && existing != disable
    {
        tracing::warn!(
            "Ignoring {param}={existing} for provider {}: dcode's model-node middleware owns the \
             retry budget, so the provider's own retry loop is disabled. Use --max-retries or \
             [retries.{provider}].max_retries to set the budget.",
            crate::paths::py_repr(provider)
        );
    }
    kwargs.insert(param, Value::from(disable));
}

/// The retry budget of the models an agent calls: Python stamps it on each
/// model `create_model` builds, from `--max-retries` and `[retries]`, and
/// falls back to the startup budget.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RetryBudget {
    /// The `[retries]` table.
    pub config: RetryConfig,
    /// `--max-retries`.
    pub cli_max_retries: Option<u32>,
    /// The startup budget, Python's `max_retries=model_retries`.
    pub fallback: u32,
}

impl RetryBudget {
    /// The budget for `--max-retries` and `[retries]`, with the startup
    /// budget of `provider`.
    pub fn new(config: RetryConfig, cli_max_retries: Option<u32>, provider: &str) -> Self {
        let fallback = config.model_retries(provider, cli_max_retries);
        Self { config, cli_max_retries, fallback }
    }

    /// Python's `_model_max_retries(request.model, self.max_retries)`.
    pub fn for_model(&self, model: &dyn ChatModel) -> u32 {
        let provider = model.provider();
        if provider.is_empty() {
            return self.fallback;
        }
        self.config.model_retries(provider, self.cli_max_retries)
    }
}

// ----- the policy ----------------------------------------------------------------

/// Python's `_is_retryable_model_error`.
pub fn is_retryable_model_error(error: &langchain::Error) -> bool {
    error.is_retryable()
}

/// Python's `_retry_after_seconds`: a usable, capped `Retry-After`.
fn retry_after_seconds(error: &langchain::Error) -> Option<f64> {
    let seconds = error.retry_after()?.as_secs_f64();
    (seconds.is_finite() && seconds > 0.0).then(|| seconds.min(MAX_RETRY_AFTER_SECONDS))
}

/// A uniform draw from `[-1, 1]`.
fn unit_jitter() -> f64 {
    let mut bytes = [0_u8; 4];
    let _ = getrandom::fill(&mut bytes);
    f64::from(u32::from_le_bytes(bytes)) / f64::from(u32::MAX) * 2.0 - 1.0
}

/// Python's `_compute_backoff_delay`.
fn backoff_delay(attempt: u32) -> f64 {
    let exponent = i32::try_from(attempt).unwrap_or(i32::MAX);
    let delay = (INITIAL_DELAY_SECONDS * BACKOFF_FACTOR.powi(exponent)).min(MAX_DELAY_SECONDS);
    if delay > 0.0 { (delay + delay * JITTER_FRACTION * unit_jitter()).max(0.0) } else { delay }
}

/// Python's `_retry_delay_seconds`.
fn retry_delay_seconds(attempt: u32, error: &langchain::Error) -> f64 {
    retry_after_seconds(error).unwrap_or_else(|| backoff_delay(attempt))
}

/// Python's `_is_groq_tool_limit_error`.
fn is_groq_tool_limit_error(error: &langchain::Error) -> bool {
    matches!(
        error,
        langchain::Error::Provider { provider, status: Some(400), message, .. }
            if provider == "groq" && message.contains("'tools' : maximum number of items is 128")
    )
}

fn status_of(error: &langchain::Error) -> String {
    match error {
        langchain::Error::Provider { status: Some(status), .. } => status.to_string(),
        _ => "None".to_owned(),
    }
}

/// Python's `_log_give_up`.
fn log_give_up(error: &langchain::Error, attempts: u32, max_retries: u32) {
    if !is_retryable_model_error(error) {
        tracing::info!("Model call failed with a non-transient {error}; not retrying");
    } else if max_retries > 0 {
        tracing::error!(
            "Model call failed after {attempts} attempts (retry budget {max_retries} exhausted): \
             {error}"
        );
    } else {
        tracing::warn!(
            "Model call failed with a transient {error} but retries are disabled (retry budget 0)"
        );
    }
}

// ----- auxiliary calls ------------------------------------------------------------

/// The process's retry budget, Python's `MODEL_RETRIES_ATTR` that
/// `create_model` stamps on each model it makes.
static AUXILIARY_BUDGET: std::sync::RwLock<Option<RetryBudget>> = std::sync::RwLock::new(None);

/// Records the retry budget of the models this process makes (Python stamps
/// it on each model in `create_model`).
pub fn set_model_retry_budget(budget: RetryBudget) {
    if let Ok(mut slot) = AUXILIARY_BUDGET.write() {
        *slot = Some(budget);
    }
}

/// Python's `_auxiliary_max_retries`: the model's budget, else the default
/// with a warning.
pub fn auxiliary_max_retries(model: &dyn ChatModel) -> u32 {
    let budget = AUXILIARY_BUDGET.read().ok().and_then(|slot| slot.clone());
    match budget {
        Some(budget) => budget.for_model(model),
        None => {
            tracing::warn!(
                "Model {} carries no dcode retry metadata; auxiliary calls fall back to \
                 {DEFAULT_MODEL_RETRIES} retries and its own SDK retry loop may still be active",
                model.model_name()
            );
            DEFAULT_MODEL_RETRIES
        }
    }
}

/// Python's `_log_auxiliary_retry`.
fn log_auxiliary_retry(attempt: u32, max_retries: u32, error: &langchain::Error) {
    tracing::warn!(
        "Auxiliary model call failed with {error} (status {}); retrying {attempt}/{max_retries}",
        status_of(error)
    );
}

/// Python's `_aretry_call` with `_delay_budget_guard(max_total_delay)`
/// and `_log_auxiliary_retry`: one fresh `call` per attempt.
///
/// # Errors
///
/// The last error (Groq's tool limit as Python's `GroqToolLimitError`).
pub async fn aretry_call<T, F, Fut>(
    mut call: F,
    max_retries: u32,
    max_total_delay: Option<f64>,
) -> langchain::Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = langchain::Result<T>>,
{
    let mut spent = 0.0;
    let mut attempt = 0;
    loop {
        let error = match call().await {
            Ok(result) => return Ok(result),
            Err(error) => error,
        };
        if matches!(error, langchain::Error::Interrupted | langchain::Error::Handoff) {
            return Err(error);
        }
        if is_groq_tool_limit_error(&error) {
            return Err(langchain::Error::Value(GROQ_TOOL_LIMIT_MESSAGE.to_owned()));
        }
        if !is_retryable_model_error(&error) || attempt >= max_retries {
            log_give_up(&error, attempt + 1, max_retries);
            return Err(error);
        }
        let delay = retry_delay_seconds(attempt, &error);
        if let Some(budget) = max_total_delay {
            if spent + delay > budget {
                tracing::warn!(
                    "Auxiliary model retries would wait {:.1}s past the total delay budget of \
                     {budget:.1}s; surfacing {error} instead",
                    spent + delay - budget
                );
                return Err(error);
            }
            spent += delay;
        }
        attempt += 1;
        log_auxiliary_retry(attempt, max_retries, &error);
        if delay > 0.0 {
            tokio::time::sleep(std::time::Duration::from_secs_f64(delay)).await;
        }
    }
}

/// Python's `aretry_model_call`: an auxiliary call of `model` with its
/// configured retry budget.
///
/// # Errors
///
/// See [`aretry_call`].
pub async fn aretry_model_call<T, F, Fut>(
    model: &dyn ChatModel,
    call: F,
    max_total_delay: Option<f64>,
) -> langchain::Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = langchain::Result<T>>,
{
    aretry_call(call, auxiliary_max_retries(model), max_total_delay).await
}

/// Python's `_RetryingModelInvoker`: a model whose calls run under
/// [`aretry_model_call`] (the offload's summary model).
pub struct RetryingModel(pub std::sync::Arc<dyn ChatModel>);

#[async_trait]
impl ChatModel for RetryingModel {
    fn provider(&self) -> &str {
        self.0.provider()
    }

    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn profile(&self) -> Option<langchain::language_models::ModelProfile> {
        self.0.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.0.supports_native_structured_output()
    }

    fn structured_output_style(
        &self,
        request: &langchain::language_models::ChatRequest,
    ) -> langchain::language_models::StructuredOutputStyle {
        self.0.structured_output_style(request)
    }

    fn llm_string(
        &self,
        call: &langchain::language_models::ChatRequest,
        settings: &langchain::language_models::ChatRequest,
    ) -> Option<String> {
        self.0.llm_string(call, settings)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.0.supports_media(media_type)
    }

    async fn generate(
        &self,
        request: &langchain::language_models::ChatRequest,
    ) -> langchain::Result<langchain::messages::AiMessage> {
        aretry_model_call(self.0.as_ref(), || self.0.generate(request), None).await
    }
}

// ----- the events -----------------------------------------------------------------

/// Python's `format_retry_status`.
pub fn format_retry_status(attempt: i64, max_retries: i64) -> String {
    format!("Retrying model request {attempt}/{max_retries}")
}

/// Python's `build_retry_event` with the correlation fields.
pub fn build_retry_event(
    attempt: u32,
    max_retries: u32,
    call_id: &str,
    failed_attempt: u32,
    output_may_have_started: bool,
) -> Value {
    json!({
        "type": "model_retry",
        "attempt": attempt,
        "max_retries": max_retries,
        "message": format_retry_status(i64::from(attempt), i64::from(max_retries)),
        "call_id": call_id,
        "failed_attempt": failed_attempt,
        "output_may_have_started": output_may_have_started,
    })
}

/// Python's `build_attempt_event`.
pub fn build_attempt_event(call_id: &str, attempt: u32, phase: &str) -> Value {
    json!({ "type": "model_attempt", "phase": phase, "call_id": call_id, "attempt": attempt })
}

/// Python's `_validated_call_id`.
pub fn validated_call_id(value: Option<&Value>) -> Option<String> {
    let text = value?.as_str()?;
    let ok = (1..=CALL_ID_MAX_LENGTH).contains(&text.chars().count())
        && text.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    ok.then(|| text.to_owned())
}

/// A strict Python `int` (not `bool`) of a JSON value.
fn py_int(value: Option<&Value>) -> Option<i64> {
    match value? {
        Value::Number(n) => n.as_i64(),
        _ => None,
    }
}

/// Python's `model_attempt_from_event`: `(phase, call_id, attempt)`.
pub fn model_attempt_from_event(event: &Value) -> Option<(String, String, i64)> {
    let phase =
        event.get("phase").and_then(Value::as_str).filter(|p| matches!(*p, "start" | "complete"));
    let call_id = validated_call_id(event.get("call_id"));
    let attempt = py_int(event.get("attempt")).filter(|a| *a >= 0);
    match (phase, call_id, attempt) {
        (Some(phase), Some(call_id), Some(attempt)) => Some((phase.to_owned(), call_id, attempt)),
        _ => {
            tracing::warn!("Ignoring malformed model_attempt lifecycle fields");
            None
        }
    }
}

/// Python's `model_retry_from_event`: `(call_id, failed_attempt,
/// output_may_have_started)`.
pub fn model_retry_from_event(event: &Value) -> Option<(String, i64, bool)> {
    let call_id = validated_call_id(event.get("call_id"));
    let failed = event.get("failed_attempt");
    let visible = event.get("output_may_have_started");
    if call_id.is_none() && failed.is_none() && visible.is_none() {
        return None;
    }
    match (call_id, py_int(failed).filter(|f| *f >= 0), visible.and_then(Value::as_bool)) {
        (Some(call_id), Some(failed), Some(visible)) => Some((call_id, failed, visible)),
        _ => {
            tracing::warn!("Ignoring malformed model_retry correlation fields");
            None
        }
    }
}

/// Python's `retry_counts_from_event`.
fn retry_counts_from_event(event: &Value) -> Option<(i64, i64)> {
    let attempt = py_int(event.get("attempt"))?;
    let max_retries = py_int(event.get("max_retries"))?;
    (1 <= attempt && attempt <= max_retries).then_some((attempt, max_retries))
}

/// Python's `retry_status_from_event`.
pub fn retry_status_from_event(event: &Value) -> String {
    match retry_counts_from_event(event) {
        Some((attempt, max_retries)) => format_retry_status(attempt, max_retries),
        None => {
            tracing::warn!("Ignoring malformed model_retry payload: {event}");
            RETRY_STATUS_FALLBACK.to_owned()
        }
    }
}

/// Python's `retry_marker_from_event`.
pub fn retry_marker_from_event(event: &Value) -> String {
    match retry_counts_from_event(event) {
        Some((attempt, max_retries)) => format!(
            "Connection dropped; the partial response above is incomplete. Retrying \
             {attempt}/{max_retries}."
        ),
        None => {
            tracing::warn!(
                "Unusable retry counts in model_retry payload; marking the superseded reply \
                 without them"
            );
            RETRY_MARKER_FALLBACK.to_owned()
        }
    }
}

/// Python's `legacy_retry_index`.
pub fn legacy_retry_index(event: &Value) -> i64 {
    py_int(event.get("attempt")).unwrap_or(-1)
}

// ----- the middleware ---------------------------------------------------------------

/// Python's `CodeModelRetryMiddleware`: retries transient model-node
/// failures without replaying completed tools, with `model_attempt`
/// start/complete events around every attempt (one `call_id` per model
/// call) and a `model_retry` event before each retry. The model's message
/// stream of each attempt carries `dcode_cache_attempt` metadata.
#[derive(Debug, Clone)]
pub struct CodeModelRetry {
    budget: RetryBudget,
    stream_output_is_visible: bool,
}

impl CodeModelRetry {
    /// The middleware with this budget.
    pub fn new(budget: RetryBudget) -> Self {
        Self { budget, stream_output_is_visible: true }
    }

    /// Python's `stream_output_is_visible=False`: the nested stream is
    /// filtered before rendering.
    #[must_use]
    pub fn stream_output_invisible(mut self) -> Self {
        self.stream_output_is_visible = false;
        self
    }

    /// Python's `_emit_stream_event`.
    fn emit(request: &ModelRequest, event: Value) {
        let kind = event.get("type").and_then(Value::as_str).unwrap_or_default().to_owned();
        if let Err(error) = request.context.emit(event) {
            tracing::warn!("Failed to emit {kind} stream event: {error}");
        }
    }
}

#[async_trait]
impl Middleware for CodeModelRetry {
    fn name(&self) -> String {
        "CodeModelRetryMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain::Result<ExtendedModelResponse> {
        let max_retries = self.budget.for_model(request.model.as_ref());
        let call_id = uuid::Uuid::new_v4().simple().to_string();
        let mut current_attempt: u32 = 0;
        let mut spent = 0.0;
        loop {
            let mut scope = Map::new();
            scope.insert("dcode_cache_attempt".into(), json!([call_id, current_attempt]));
            let tap = langgraph::MessageStreamTap::new(scope);
            let mut start = build_attempt_event(&call_id, current_attempt, "start");
            let activity = if self.stream_output_is_visible {
                crate::cold_cache::current_cache_request()
            } else {
                None
            };
            if let Some(activity) = &activity {
                let mut live = activity.lock().unwrap_or_else(PoisonError::into_inner);
                live.requested_at = crate::cold_cache::iso_utc(chrono::Utc::now());
                start["cache_activity"] = live.to_value();
            }
            Self::emit(&request, start);
            let error = match tap.scope(next.call(request.clone())).await {
                Ok(response) => {
                    let mut complete = build_attempt_event(&call_id, current_attempt, "complete");
                    if activity.is_some() {
                        let (read, write) =
                            crate::configurable_model::response_cache_use(&response);
                        complete["cache_read"] = Value::Bool(read);
                        complete["cache_write"] = Value::Bool(write);
                    }
                    Self::emit(&request, complete);
                    return Ok(ExtendedModelResponse::from(response));
                }
                Err(error) => error,
            };
            if matches!(error, langchain::Error::Interrupted | langchain::Error::Handoff) {
                return Err(error);
            }
            if is_groq_tool_limit_error(&error) {
                return Err(langchain::Error::Value(GROQ_TOOL_LIMIT_MESSAGE.to_owned()));
            }
            if !is_retryable_model_error(&error) || current_attempt >= max_retries {
                log_give_up(&error, current_attempt + 1, max_retries);
                return Err(error);
            }
            let delay = retry_delay_seconds(current_attempt, &error);
            if spent + delay > MAX_INTERACTIVE_TOTAL_DELAY_SECONDS {
                tracing::warn!(
                    "Interactive model retries would wait {:.1}s past the total delay budget of \
                     {MAX_INTERACTIVE_TOTAL_DELAY_SECONDS:.1}s; surfacing {error} instead",
                    spent + delay - MAX_INTERACTIVE_TOTAL_DELAY_SECONDS
                );
                return Err(error);
            }
            spent += delay;
            let attempt = current_attempt + 1;
            let event = build_retry_event(
                attempt,
                max_retries,
                &call_id,
                current_attempt,
                tap.has_streamed() && self.stream_output_is_visible,
            );
            tracing::warn!(
                "Model call failed with {error} (status {}); {}",
                status_of(&error),
                format_retry_status(i64::from(attempt), i64::from(max_retries))
            );
            Self::emit(&request, event);
            current_attempt = attempt;
            if delay > 0.0 {
                tokio::time::sleep(std::time::Duration::from_secs_f64(delay)).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn section(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn retry_config_follows_python_precedence_and_diagnostics() {
        let known: HashSet<String> = ["anthropic".to_owned()].into();
        let config = RetryConfig::parse(
            &section(json!({
                "max_retries": 2,
                "anthropic": {"max_retries": 7, "extra": 1},
                "mystery": {"max_retries": -1},
                "custom": {"param": "class"},
                "bad": 3,
            })),
            Some(&known),
        );
        assert_eq!(config.max_retries, Some(2));
        assert_eq!(config.model_retries("anthropic", None), 7);
        assert_eq!(config.model_retries("openai", None), 2);
        assert_eq!(config.model_retries("anthropic", Some(0)), 0);
        assert_eq!(RetryConfig::default().model_retries("x", None), DEFAULT_MODEL_RETRIES);
        assert!(
            config
                .warnings
                .contains(&"Ignoring [retries.anthropic].extra=1 in config.toml".to_owned())
        );
        assert!(
            config.warnings.contains(
                &"[retries.mystery] in config.toml names an \
            unrecognized provider; it applies only if 'mystery' is the provider dcode builds"
                    .to_owned()
            )
        );
        assert!(
            config.warnings.contains(
                &"Ignoring [retries.mystery].max_retries=-1 in config.toml (expected int >= 0)"
                    .to_owned()
            )
        );
        assert!(
            config.warnings.contains(
                &"Ignoring [retries.custom].param='class' in config.toml (expected Python \
              identifier string)"
                    .to_owned()
            )
        );
        assert!(config.warnings.contains(&"Ignoring [retries].bad=3 in config.toml".to_owned()));
    }

    #[test]
    fn provider_retries_are_disabled_with_the_provider_value() {
        let config = RetryConfig::default();
        let mut kwargs = Map::new();
        kwargs.insert("max_retries".into(), json!(4));
        disable_provider_retries(&config, "anthropic", &mut kwargs);
        assert_eq!(kwargs["max_retries"], json!(0));
        let mut kwargs = Map::new();
        disable_provider_retries(&config, "google_genai", &mut kwargs);
        assert_eq!(kwargs["max_retries"], json!(1));
        let mut kwargs = Map::new();
        disable_provider_retries(&config, "ollama", &mut kwargs);
        assert!(kwargs.is_empty());
        let custom = RetryConfig::parse(&section(json!({"acme": {"param": "retries"}})), None);
        let mut kwargs = Map::new();
        disable_provider_retries(&custom, "acme", &mut kwargs);
        assert_eq!(kwargs["retries"], json!(0));
    }

    #[test]
    fn events_validate_like_python() {
        let event = build_retry_event(2, 5, "abc", 1, true);
        assert_eq!(retry_status_from_event(&event), "Retrying model request 2/5");
        assert_eq!(
            retry_marker_from_event(&event),
            "Connection dropped; the partial response above is incomplete. Retrying 2/5."
        );
        assert_eq!(model_retry_from_event(&event), Some(("abc".into(), 1, true)));
        assert_eq!(
            retry_status_from_event(&json!({"attempt": 6, "max_retries": 5})),
            RETRY_STATUS_FALLBACK
        );
        assert_eq!(model_retry_from_event(&json!({"type": "model_retry"})), None);
        assert_eq!(
            model_retry_from_event(&json!({"call_id": "a b", "failed_attempt": 0,
            "output_may_have_started": false})),
            None
        );
        let start = build_attempt_event("abc", 0, "start");
        assert_eq!(model_attempt_from_event(&start), Some(("start".into(), "abc".into(), 0)));
        assert_eq!(
            model_attempt_from_event(&json!({"phase": "start", "call_id": "x",
            "attempt": true})),
            None
        );
        assert_eq!(validated_call_id(Some(&json!("a".repeat(65)))), None);
        assert_eq!(legacy_retry_index(&json!({"attempt": 3})), 3);
    }

    #[test]
    fn backoff_stays_within_the_jittered_curve() {
        for attempt in 0..8 {
            let base =
                (INITIAL_DELAY_SECONDS * BACKOFF_FACTOR.powi(attempt)).min(MAX_DELAY_SECONDS);
            let delay = backoff_delay(u32::try_from(attempt).unwrap());
            assert!(delay >= base * 0.9 - 1e-9 && delay <= base * 1.1 + 1e-9, "{attempt}: {delay}");
        }
    }

    fn transient(retry_after: Option<std::time::Duration>) -> langchain::Error {
        langchain::Error::Provider {
            provider: "anthropic".into(),
            status: Some(529),
            message: "overloaded".into(),
            retryable: true,
            retry_after,
        }
    }

    #[tokio::test]
    async fn auxiliary_calls_retry_within_the_budget_and_delay_guard() {
        // Transient failures are retried until success.
        let calls = std::sync::atomic::AtomicU32::new(0);
        let result = aretry_call(
            || async {
                let n = calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n < 2 { Err(transient(None)) } else { Ok(n) }
            },
            5,
            None,
        )
        .await;
        assert_eq!(result.unwrap(), 2);
        // The retry budget bounds the attempts.
        calls.store(0, std::sync::atomic::Ordering::SeqCst);
        let result: langchain::Result<()> = aretry_call(
            || async {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err(transient(None))
            },
            2,
            None,
        )
        .await;
        assert!(result.is_err());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);
        // A `Retry-After` past the total delay budget surfaces the error.
        calls.store(0, std::sync::atomic::Ordering::SeqCst);
        let result: langchain::Result<()> = aretry_call(
            || async {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err(transient(Some(std::time::Duration::from_secs(50))))
            },
            5,
            Some(45.0),
        )
        .await;
        assert!(result.is_err());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        // Errors that are not transient are not retried; Groq's tool limit
        // becomes Python's `GroqToolLimitError`.
        calls.store(0, std::sync::atomic::Ordering::SeqCst);
        let result: langchain::Result<()> = aretry_call(
            || async {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err(langchain::Error::Provider {
                    provider: "groq".into(),
                    status: Some(400),
                    message: "'tools' : maximum number of items is 128".into(),
                    retryable: false,
                    retry_after: None,
                })
            },
            5,
            None,
        )
        .await;
        assert_eq!(
            result.unwrap_err().to_string(),
            langchain::Error::Value(GROQ_TOOL_LIMIT_MESSAGE.into()).to_string()
        );
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
