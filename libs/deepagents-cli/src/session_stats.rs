//! Python's `deepagents_code._session_stats`: per-request token and cost
//! accounting for streamed model messages, with one ledger row per API call
//! however its usage arrives, plus the cost formatters.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde_json::{Map, Value};

use crate::cost_tracking::{
    MODEL_INVOCATION_METADATA_KEY, MODEL_USAGE_EVENT_TYPE, MODEL_USAGE_EVENT_VERSION,
    SUMMARIZATION_STARTED_EVENT_TYPE, cache_token_counts, estimate_cost, resolve_message_model,
};

/// Python's `_CONFIGURED_PROVIDER_METADATA_KEY`.
const CONFIGURED_PROVIDER_METADATA_KEY: &str = "deepagents_code_configured_provider";
/// Python's `_CONFIGURED_MODEL_METADATA_KEY`.
const CONFIGURED_MODEL_METADATA_KEY: &str = "deepagents_code_configured_model";

/// Python's `UsageKind`: the billing class of a model request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum UsageKind {
    /// The main assistant.
    Assistant,
    /// Nested agents.
    Subagent,
    /// Summarization (offload).
    Offload,
    /// The Auto mode classifier.
    Auto,
}

/// Python's `USAGE_KIND_ORDER`.
pub const USAGE_KIND_ORDER: [UsageKind; 4] =
    [UsageKind::Assistant, UsageKind::Subagent, UsageKind::Offload, UsageKind::Auto];

impl UsageKind {
    /// Python's `USAGE_KIND_LABELS`.
    pub fn label(self) -> &'static str {
        match self {
            Self::Assistant => "Assistant",
            Self::Subagent => "Subagents",
            Self::Offload => "Offload",
            Self::Auto => "Auto mode",
        }
    }
}

/// Python's `classify_usage_kind`.
pub fn classify_usage_kind(
    is_main_agent: bool,
    metadata: Option<&Map<String, Value>>,
) -> UsageKind {
    if !is_main_agent {
        return UsageKind::Subagent;
    }
    match metadata.and_then(|m| m.get("lc_source")).and_then(Value::as_str) {
        Some("summarization") => UsageKind::Offload,
        Some("auto_mode_classifier") => UsageKind::Auto,
        _ => UsageKind::Assistant,
    }
}

/// Python's `ModelStats`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelStats {
    /// Requests made to this model.
    pub request_count: i64,
    /// Human turns started with this model.
    pub invocation_count: i64,
    /// Input tokens.
    pub input_tokens: i64,
    /// Output tokens.
    pub output_tokens: i64,
    /// Estimated cost of the priced requests.
    pub cost_usd: f64,
    /// Requests with an estimate.
    pub priced_request_count: i64,
    /// Provider, or empty.
    pub provider: String,
    /// Model name.
    pub model_name: String,
}

/// Python's `KindStats`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KindStats {
    /// Requests in this bucket.
    pub request_count: i64,
    /// Input tokens.
    pub input_tokens: i64,
    /// Output tokens.
    pub output_tokens: i64,
    /// Estimated cost of the priced requests.
    pub cost_usd: f64,
    /// Requests with an estimate.
    pub priced_request_count: i64,
}

/// Python's `SessionStats`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionStats {
    /// API requests made.
    pub request_count: i64,
    /// Human turns.
    pub invocation_count: i64,
    /// Input tokens.
    pub input_tokens: i64,
    /// Output tokens.
    pub output_tokens: i64,
    /// Prompt tokens read from caches.
    pub cache_read_tokens: i64,
    /// Prompt tokens written to caches.
    pub cache_write_tokens: i64,
    /// Estimated cost of the priced requests.
    pub total_cost_usd: f64,
    /// Requests with an estimate.
    pub priced_request_count: i64,
    /// Wall-clock seconds.
    pub wall_time_seconds: f64,
    /// Per `(provider, model)`, in insertion order.
    pub per_model: Vec<((String, String), ModelStats)>,
    /// Per usage kind.
    pub per_kind: BTreeMap<UsageKind, KindStats>,
}

impl SessionStats {
    fn model_entry(&mut self, provider: &str, model_name: &str) -> &mut ModelStats {
        let key = (provider.to_owned(), model_name.to_owned());
        let index = match self.per_model.iter().position(|(k, _)| *k == key) {
            Some(index) => index,
            None => {
                let stats = ModelStats {
                    provider: provider.to_owned(),
                    model_name: model_name.to_owned(),
                    ..ModelStats::default()
                };
                self.per_model.push((key, stats));
                self.per_model.len() - 1
            }
        };
        &mut self.per_model[index].1
    }

    /// Python's `record_invocation`.
    pub fn record_invocation(&mut self, model_name: &str, provider: &str) {
        self.invocation_count += 1;
        let model_name = if model_name.is_empty() { "Unknown" } else { model_name };
        self.model_entry(provider, model_name).invocation_count += 1;
    }

    /// Python's `record_request`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_request(
        &mut self,
        model_name: &str,
        input: i64,
        output: i64,
        provider: &str,
        cost_usd: Option<f64>,
        kind: UsageKind,
        cache_read: i64,
        cache_write: i64,
    ) {
        self.request_count += 1;
        self.input_tokens += input;
        self.output_tokens += output;
        self.cache_read_tokens += cache_read;
        self.cache_write_tokens += cache_write;
        if let Some(cost) = cost_usd {
            self.total_cost_usd += cost;
            self.priced_request_count += 1;
        }
        let kind_entry = self.per_kind.entry(kind).or_default();
        kind_entry.request_count += 1;
        kind_entry.input_tokens += input;
        kind_entry.output_tokens += output;
        if let Some(cost) = cost_usd {
            kind_entry.cost_usd += cost;
            kind_entry.priced_request_count += 1;
        }
        if !model_name.is_empty() {
            let entry = self.model_entry(provider, model_name);
            entry.request_count += 1;
            entry.input_tokens += input;
            entry.output_tokens += output;
            if let Some(cost) = cost_usd {
                entry.cost_usd += cost;
                entry.priced_request_count += 1;
            }
        }
    }

    /// Python's `retract_request`.
    pub fn retract_request(&mut self, recorded: &RecordedRequest) {
        let (input, output, cost) =
            (recorded.input_tokens, recorded.output_tokens, recorded.cost_usd);
        self.request_count -= 1;
        self.input_tokens -= input;
        self.output_tokens -= output;
        self.cache_read_tokens -= recorded.cache_read_tokens;
        self.cache_write_tokens -= recorded.cache_write_tokens;
        if let Some(cost) = cost {
            self.total_cost_usd -= cost;
            self.priced_request_count -= 1;
        }
        if let Some(kind_entry) = self.per_kind.get_mut(&recorded.kind) {
            kind_entry.request_count -= 1;
            kind_entry.input_tokens -= input;
            kind_entry.output_tokens -= output;
            if let Some(cost) = cost {
                kind_entry.cost_usd -= cost;
                kind_entry.priced_request_count -= 1;
            }
            if kind_entry.request_count <= 0 {
                self.per_kind.remove(&recorded.kind);
            }
        }
        if !recorded.model_name.is_empty() {
            let key = (recorded.provider.clone(), recorded.model_name.clone());
            if let Some(index) = self.per_model.iter().position(|(k, _)| *k == key) {
                let entry = &mut self.per_model[index].1;
                entry.request_count -= 1;
                entry.input_tokens -= input;
                entry.output_tokens -= output;
                if let Some(cost) = cost {
                    entry.cost_usd -= cost;
                    entry.priced_request_count -= 1;
                }
                if entry.request_count <= 0 && entry.invocation_count == 0 {
                    self.per_model.remove(index);
                }
            }
        }
    }

    /// Python's `merge`.
    pub fn merge(&mut self, other: &Self) {
        self.request_count += other.request_count;
        self.invocation_count += other.invocation_count;
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.cache_read_tokens += other.cache_read_tokens;
        self.cache_write_tokens += other.cache_write_tokens;
        self.total_cost_usd += other.total_cost_usd;
        self.priced_request_count += other.priced_request_count;
        self.wall_time_seconds += other.wall_time_seconds;
        for ((provider, model), ms) in &other.per_model {
            let entry = self.model_entry(provider, model);
            entry.request_count += ms.request_count;
            entry.invocation_count += ms.invocation_count;
            entry.input_tokens += ms.input_tokens;
            entry.output_tokens += ms.output_tokens;
            entry.cost_usd += ms.cost_usd;
            entry.priced_request_count += ms.priced_request_count;
        }
        for (kind, ks) in &other.per_kind {
            let entry = self.per_kind.entry(*kind).or_default();
            entry.request_count += ks.request_count;
            entry.input_tokens += ks.input_tokens;
            entry.output_tokens += ks.output_tokens;
            entry.cost_usd += ks.cost_usd;
            entry.priced_request_count += ks.priced_request_count;
        }
    }
}

/// Python's `UsageLedgerKey`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LedgerKey {
    /// Python's `ModelInvocationKey`.
    Invocation(String),
    /// Python's `MessageUsageKey(message_id, attempt_scope)`.
    Message(String, Option<String>),
}

/// Python's `RecordedRequest`.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedRequest {
    /// Model recorded under.
    pub model_name: String,
    /// Provider recorded under.
    pub provider: String,
    /// Kind recorded under.
    pub kind: UsageKind,
    /// Running input tokens.
    pub input_tokens: i64,
    /// Running output tokens.
    pub output_tokens: i64,
    /// Running cache reads.
    pub cache_read_tokens: i64,
    /// Running cache writes.
    pub cache_write_tokens: i64,
    /// Estimate of the whole request so far.
    pub cost_usd: Option<f64>,
    /// Merged usage so far.
    pub usage_metadata: Value,
    /// Whether the usage is complete.
    pub finalized: bool,
    /// Message ids seen for the invocation.
    pub message_ids: BTreeSet<String>,
    /// Canonical ledger key.
    pub ledger_key: Option<LedgerKey>,
    /// Stable provisional bucket.
    pub request_bucket: Option<String>,
    /// Model run id.
    pub invocation_id: Option<String>,
    /// Scoped identities pointing here.
    pub aliases: BTreeSet<LedgerKey>,
}

/// The request ledger of a stream consumer.
pub type Ledger = HashMap<LedgerKey, RecordedRequest>;

/// Python's `RecordedUsage`.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedUsage {
    /// Input-token delta.
    pub input_tokens: i64,
    /// Output-token delta.
    pub output_tokens: i64,
    /// Cost delta, `None` when unpriced.
    pub cost_usd: Option<f64>,
    /// Running total of the request.
    pub request_tokens: i64,
    /// Provisional bucket key.
    pub request_id: Option<String>,
    /// Whether this only revises spend already reported.
    pub is_correction: bool,
}

/// What of a streamed model message the accounting reads.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UsageMessage {
    /// LangChain `usage_metadata`.
    pub usage: Option<Value>,
    /// The message id.
    pub id: Option<String>,
    /// `response_metadata`.
    pub response_metadata: Map<String, Value>,
    /// An `AIMessageChunk` rather than a completed message.
    pub chunk: bool,
}

impl UsageMessage {
    /// A streamed chunk.
    pub fn from_chunk(chunk: &langchain::messages::AiMessageChunk) -> Self {
        Self {
            usage: chunk.usage.as_ref().and_then(|u| serde_json::to_value(u).ok()),
            id: chunk.id.clone(),
            response_metadata: with_model(&chunk.response_metadata, chunk.model.as_deref()),
            chunk: true,
        }
    }

    /// A completed reply.
    pub fn from_message(message: &langchain::messages::AiMessage) -> Self {
        Self {
            usage: message.usage.as_ref().and_then(|u| serde_json::to_value(u).ok()),
            id: message.id.clone(),
            response_metadata: with_model(&message.response_metadata, message.model.as_deref()),
            chunk: false,
        }
    }
}

/// Rust replies name the model in a field; Python reads it from
/// `response_metadata["model_name"]`.
fn with_model(metadata: &Map<String, Value>, model: Option<&str>) -> Map<String, Value> {
    let mut metadata = metadata.clone();
    if let Some(model) = model.filter(|m| !m.is_empty())
        && !metadata.contains_key("model_name")
        && !metadata.contains_key("model")
    {
        metadata.insert("model_name".into(), Value::from(model));
    }
    metadata
}

fn provisional_bucket_key(request_id: Option<&LedgerKey>) -> Option<String> {
    match request_id? {
        LedgerKey::Invocation(id) => Some(crate::paths::py_repr(id)),
        LedgerKey::Message(id, Some(scope)) => {
            Some(format!("({}, {})", crate::paths::py_repr(scope), crate::paths::py_repr(id)))
        }
        LedgerKey::Message(id, None) => Some(id.clone()),
    }
}

/// Python's `finalize_recorded_requests`.
pub fn finalize_recorded_requests(ledger: &mut Ledger) {
    let entries: Vec<(LedgerKey, RecordedRequest)> =
        ledger.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    for (key, recorded) in entries {
        if Some(&key) != recorded.ledger_key.as_ref() {
            continue;
        }
        let mut closed = recorded.clone();
        closed.finalized = true;
        for alias in &closed.aliases {
            if ledger.get(alias) == Some(&recorded) {
                ledger.insert(alias.clone(), closed.clone());
            }
        }
        for id in &closed.message_ids {
            ledger.insert(LedgerKey::Message(id.clone(), None), closed.clone());
        }
    }
}

fn usage_ledger_key(
    ledger: &Ledger,
    message_id: Option<&str>,
    attempt_scope: Option<&str>,
    invocation_id: Option<&str>,
) -> (Option<LedgerKey>, BTreeSet<LedgerKey>) {
    let message_key =
        message_id.map(|id| LedgerKey::Message(id.to_owned(), attempt_scope.map(str::to_owned)));
    let run_key = invocation_id.map(|id| LedgerKey::Invocation(id.to_owned()));
    let aliases: BTreeSet<LedgerKey> = run_key.iter().chain(message_key.iter()).cloned().collect();
    for key in [&run_key, &message_key].into_iter().flatten() {
        if let Some(previous) = ledger.get(key)
            && (invocation_id.is_none()
                || previous.invocation_id.is_none()
                || previous.invocation_id.as_deref() == invocation_id)
        {
            return (previous.ledger_key.clone(), aliases);
        }
    }
    (run_key.or(message_key), aliases)
}

fn names_a_model(message: &UsageMessage) -> bool {
    let truthy = |key: &str| {
        message.response_metadata.get(key).is_some_and(|v| match v {
            Value::Null | Value::Bool(false) => false,
            Value::String(s) => !s.is_empty(),
            _ => true,
        })
    };
    truthy("model_name") || truthy("model")
}

fn int_field(usage: &Value, key: &str) -> Option<i64> {
    usage.get(key).filter(|v| v.is_i64() || v.is_u64()).and_then(Value::as_i64)
}

fn positive(usage: &Value, key: &str) -> i64 {
    int_field(usage, key).filter(|v| *v > 0).unwrap_or(0)
}

fn carries_token_counts(usage: &Value) -> bool {
    ["input_tokens", "output_tokens", "total_tokens"]
        .iter()
        .any(|key| int_field(usage, key).is_some_and(|v| v != 0))
}

fn display_token_counts(usage: &Value) -> (i64, i64) {
    let input = positive(usage, "input_tokens");
    let output = positive(usage, "output_tokens");
    if input == 0 && output == 0 {
        return (positive(usage, "total_tokens"), 0);
    }
    (input, output)
}

/// LangChain's `add_usage`: integer fields summed, nested details too.
fn add_usage(left: &Value, right: &Value) -> Option<Value> {
    match (left, right) {
        (Value::Object(l), Value::Object(r)) => {
            let mut out = l.clone();
            for (key, value) in r {
                let merged = match l.get(key) {
                    Some(existing) => add_usage(existing, value)?,
                    None => value.clone(),
                };
                out.insert(key.clone(), merged);
            }
            Some(Value::Object(out))
        }
        (Value::Number(a), Value::Number(b)) => Some(Value::from(a.as_i64()? + b.as_i64()?)),
        _ => None,
    }
}

fn merge_usage(left: &Value, right: &Value) -> Value {
    add_usage(left, right).unwrap_or_else(|| {
        tracing::warn!(
            "Could not merge streamed usage metadata; this chunk's tokens and cost are missing \
             from the request."
        );
        left.clone()
    })
}

fn cost_delta(
    previous: Option<f64>,
    cost: Option<f64>,
    model: &str,
    previous_model: &str,
) -> Option<f64> {
    match cost {
        None => {
            let previous = previous?;
            tracing::warn!(
                "Re-filing a request under the model it named made it unpriceable; dropping \
                 {previous:.6} USD from the session total. from={previous_model:?} to={model:?}"
            );
            Some(-previous)
        }
        Some(cost) => Some(cost - previous.unwrap_or(0.0)),
    }
}

/// Where a message is priced.
#[derive(Debug, Clone, Copy)]
pub struct Fallback<'a> {
    /// Model when the reply names none.
    pub model: &'a str,
    /// Provider when the reply names none.
    pub provider: &'a str,
    /// Stream metadata of the request.
    pub request_metadata: Option<&'a Map<String, Value>>,
    /// Billing class.
    pub kind: UsageKind,
}

fn resolve_usage_model(message: &UsageMessage, fallback: Fallback<'_>) -> (String, String) {
    let metadata = fallback.request_metadata;
    let configured = |key: &str| {
        metadata.and_then(|m| m.get(key)).and_then(Value::as_str).filter(|s| !s.is_empty())
    };
    let provider = configured(CONFIGURED_PROVIDER_METADATA_KEY);
    let model = configured(CONFIGURED_MODEL_METADATA_KEY);
    resolve_message_model(
        &message.response_metadata,
        model.unwrap_or(fallback.model),
        provider.unwrap_or(fallback.provider),
        provider.is_some() || fallback.kind == UsageKind::Assistant,
    )
}

fn cache_counts(usage: &Value) -> (i64, i64) {
    let (reads, (a, b, c)) = cache_token_counts(Some(usage));
    let to_i = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
    (to_i(reads), to_i(a.saturating_add(b).saturating_add(c)))
}

#[allow(clippy::too_many_arguments)]
fn new_record(
    model_name: String,
    provider: String,
    kind: UsageKind,
    tokens: (i64, i64, i64, i64),
    cost_usd: Option<f64>,
    usage_metadata: Value,
    finalized: bool,
    message_ids: BTreeSet<String>,
) -> RecordedRequest {
    RecordedRequest {
        model_name,
        provider,
        kind,
        input_tokens: tokens.0,
        output_tokens: tokens.1,
        cache_read_tokens: tokens.2,
        cache_write_tokens: tokens.3,
        cost_usd,
        usage_metadata,
        finalized,
        message_ids,
        ledger_key: None,
        request_bucket: None,
        invocation_id: None,
        aliases: BTreeSet::new(),
    }
}

/// Python's `record_message_usage`.
pub fn record_message_usage(
    stats: &mut SessionStats,
    message: &UsageMessage,
    fallback: Fallback<'_>,
    ledger: &mut Ledger,
    attempt_scope: Option<&str>,
    invocation_id: Option<&str>,
) -> Option<RecordedUsage> {
    let usage = message.usage.as_ref().filter(|u| u.as_object().is_some_and(|o| !o.is_empty()))?;
    let message_id = message.id.as_deref().filter(|id| !id.is_empty());
    let metadata_id = fallback
        .request_metadata
        .and_then(|m| m.get(MODEL_INVOCATION_METADATA_KEY))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let mut invocation_id = invocation_id.or(metadata_id).map(str::to_owned);
    if invocation_id.is_none()
        && let Some(id) = message_id
        && let Some(rest) = id.strip_prefix("lc_run--")
    {
        invocation_id = Some(lc_run_uuid(rest).unwrap_or_else(|| rest.to_owned()));
    }
    let (mut request_id, mut aliases) =
        usage_ledger_key(ledger, message_id, attempt_scope, invocation_id.as_deref());
    let previous = request_id.as_ref().and_then(|k| ledger.get(k)).cloned();
    let request_bucket = match &previous {
        Some(previous) => previous.request_bucket.clone(),
        None => provisional_bucket_key(request_id.as_ref()),
    };
    if let (Some(previous), Some(invocation)) = (&previous, &invocation_id) {
        let key = LedgerKey::Invocation(invocation.clone());
        ledger.insert(key.clone(), previous.clone());
        request_id = Some(key);
    }
    let result = record_inner(stats, message, usage, fallback, ledger, request_id.as_ref());
    if let Some(key) = &request_id
        && let Some(updated) = ledger.get(key).cloned()
    {
        if let Some(previous) = &previous {
            aliases.extend(
                previous.aliases.iter().filter(|a| ledger.get(*a) == Some(previous)).cloned(),
            );
        }
        let mut updated = updated;
        updated.ledger_key = Some(key.clone());
        updated.request_bucket.clone_from(&request_bucket);
        updated.invocation_id = invocation_id
            .clone()
            .or_else(|| previous.as_ref().and_then(|p| p.invocation_id.clone()));
        aliases.insert(key.clone());
        updated.aliases = aliases;
        if let Some(id) = message_id {
            updated.message_ids.insert(id.to_owned());
        }
        for alias in updated.aliases.clone() {
            ledger.insert(alias, updated.clone());
        }
    }
    result.map(|mut r| {
        r.request_id = request_bucket;
        r
    })
}

/// The UUID of `lc_run--{uuid}[-{n}]`.
fn lc_run_uuid(rest: &str) -> Option<String> {
    let (uuid, suffix) = if rest.len() > 36 { rest.split_at(36) } else { (rest, "") };
    let groups: Vec<&str> = uuid.split('-').collect();
    let lengths = [8, 4, 4, 4, 12];
    let valid = groups.len() == 5
        && groups
            .iter()
            .zip(lengths)
            .all(|(g, n)| g.len() == n && g.chars().all(|c| c.is_ascii_hexdigit()));
    let suffix_ok = suffix.is_empty()
        || suffix
            .strip_prefix('-')
            .is_some_and(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()));
    (valid && suffix_ok).then(|| uuid.to_owned())
}

fn record_inner(
    stats: &mut SessionStats,
    message: &UsageMessage,
    usage: &Value,
    fallback: Fallback<'_>,
    ledger: &mut Ledger,
    request_id: Option<&LedgerKey>,
) -> Option<RecordedUsage> {
    let previous = request_id.and_then(|k| ledger.get(k)).cloned();
    if let (Some(key), Some(previous)) = (request_id, &previous)
        && !message.chunk
    {
        if previous.finalized {
            return None;
        }
        return Some(finalize_from_completed(
            stats, message, previous, usage, fallback, ledger, key,
        ));
    }
    let (mut input, mut output) = display_token_counts(usage);
    if previous.as_ref().is_some_and(|p| p.finalized) {
        return None;
    }
    let revises = previous.is_some() && carries_token_counts(usage);
    if input == 0 && output == 0 && !revises {
        if let (Some(previous), Some(key)) = (&previous, request_id)
            && names_a_model(message)
        {
            let (model, provider) = resolve_usage_model(message, fallback);
            if (model.as_str(), provider.as_str())
                == (previous.model_name.as_str(), previous.provider.as_str())
            {
                return None;
            }
            let cost = estimate_cost(Some(&previous.usage_metadata), &model, &provider);
            stats.retract_request(previous);
            stats.record_request(
                &model,
                previous.input_tokens,
                previous.output_tokens,
                &provider,
                cost,
                previous.kind,
                previous.cache_read_tokens,
                previous.cache_write_tokens,
            );
            ledger.insert(
                key.clone(),
                new_record(
                    model.clone(),
                    provider,
                    previous.kind,
                    (
                        previous.input_tokens,
                        previous.output_tokens,
                        previous.cache_read_tokens,
                        previous.cache_write_tokens,
                    ),
                    cost,
                    previous.usage_metadata.clone(),
                    previous.finalized,
                    previous.message_ids.clone(),
                ),
            );
            let delta = cost_delta(previous.cost_usd, cost, &model, &previous.model_name)?;
            return Some(RecordedUsage {
                input_tokens: 0,
                output_tokens: 0,
                cost_usd: Some(delta),
                request_tokens: previous.input_tokens + previous.output_tokens,
                request_id: provisional_bucket_key(Some(key)),
                is_correction: true,
            });
        }
        return None;
    }
    let (mut model, mut provider) = resolve_usage_model(message, fallback);
    let mut accumulated = usage.clone();
    if let Some(previous) = &previous {
        stats.retract_request(previous);
        if !names_a_model(message) {
            model.clone_from(&previous.model_name);
            provider.clone_from(&previous.provider);
        }
        accumulated = merge_usage(&previous.usage_metadata, usage);
        (input, output) = display_token_counts(&accumulated);
    }
    let cost = estimate_cost(Some(&accumulated), &model, &provider);
    let (reads, writes) = cache_counts(&accumulated);
    stats.record_request(&model, input, output, &provider, cost, fallback.kind, reads, writes);
    if let Some(key) = request_id {
        ledger.insert(
            key.clone(),
            new_record(
                model.clone(),
                provider.clone(),
                fallback.kind,
                (input, output, reads, writes),
                cost,
                accumulated,
                !message.chunk,
                previous.as_ref().map(|p| p.message_ids.clone()).unwrap_or_default(),
            ),
        );
    }
    let previous_model = previous.as_ref().map_or(model.as_str(), |p| p.model_name.as_str());
    Some(RecordedUsage {
        input_tokens: input - previous.as_ref().map_or(0, |p| p.input_tokens),
        output_tokens: output - previous.as_ref().map_or(0, |p| p.output_tokens),
        cost_usd: cost_delta(
            previous.as_ref().and_then(|p| p.cost_usd),
            cost,
            &model,
            previous_model,
        ),
        request_tokens: input + output,
        request_id: provisional_bucket_key(request_id),
        is_correction: false,
    })
}

fn finalize_from_completed(
    stats: &mut SessionStats,
    message: &UsageMessage,
    previous: &RecordedRequest,
    usage: &Value,
    fallback: Fallback<'_>,
    ledger: &mut Ledger,
    key: &LedgerKey,
) -> RecordedUsage {
    let (mut model, mut provider) = resolve_usage_model(message, fallback);
    if !names_a_model(message) {
        model.clone_from(&previous.model_name);
        provider.clone_from(&previous.provider);
    }
    let (input, output) = display_token_counts(usage);
    let cost = estimate_cost(Some(usage), &model, &provider);
    let (reads, writes) = cache_counts(usage);
    if input == 0 && output == 0 && carries_token_counts(&previous.usage_metadata) {
        tracing::warn!(
            "A completed message states no token counts, so it replaces its chunks with zero. \
             request_id={key:?} dropped={}/{}",
            previous.input_tokens,
            previous.output_tokens
        );
    }
    stats.retract_request(previous);
    stats.record_request(&model, input, output, &provider, cost, fallback.kind, reads, writes);
    let mut ids = previous.message_ids.clone();
    if let Some(id) = message.id.as_ref().filter(|id| !id.is_empty()) {
        ids.insert(id.clone());
    }
    ledger.insert(
        key.clone(),
        new_record(
            model.clone(),
            provider,
            fallback.kind,
            (input, output, reads, writes),
            cost,
            usage.clone(),
            true,
            ids,
        ),
    );
    RecordedUsage {
        input_tokens: input - previous.input_tokens,
        output_tokens: output - previous.output_tokens,
        cost_usd: cost_delta(previous.cost_usd, cost, &model, &previous.model_name),
        request_tokens: input + output,
        request_id: provisional_bucket_key(Some(key)),
        is_correction: true,
    }
}

/// Python's `is_model_usage_event`.
pub fn is_model_usage_event(data: &Value) -> bool {
    data.get("type").and_then(Value::as_str) == Some(MODEL_USAGE_EVENT_TYPE)
}

/// Python's `is_summarization_started_event`.
pub fn is_summarization_started_event(data: &Value) -> bool {
    data.get("type").and_then(Value::as_str) == Some(SUMMARIZATION_STARTED_EVENT_TYPE)
}

/// Python's `record_model_usage_event`.
pub fn record_model_usage_event(
    stats: &mut SessionStats,
    data: &Value,
    active_thread_id: &str,
    fallback_model: &str,
    fallback_provider: &str,
    ledger: &mut Ledger,
) -> Option<RecordedUsage> {
    if !is_model_usage_event(data) {
        return None;
    }
    if data.get("version").and_then(Value::as_u64) != Some(MODEL_USAGE_EVENT_VERSION)
        || data.get("version").is_some_and(Value::is_boolean)
    {
        tracing::debug!("Ignoring a nested usage event of an unknown version");
        return None;
    }
    let text = |key: &str| data.get(key).and_then(Value::as_str);
    let request_id = text("request_id").filter(|s| !s.is_empty());
    let invocation_ok = data.get("invocation_id").is_none_or(|v| v.is_string() || v.is_null());
    let thread_id = text("thread_id").filter(|s| !s.is_empty());
    let scope = text("scope");
    let usage = data.get("usage_metadata").filter(|u| u.as_object().is_some_and(|o| !o.is_empty()));
    let (Some(request_id), Some(thread_id), Some(scope), Some(usage), Some(model), Some(provider)) =
        (request_id, thread_id, scope, usage, text("model_name"), text("provider"))
    else {
        tracing::debug!("Ignoring a malformed nested usage event");
        return None;
    };
    if !invocation_ok || (scope.is_empty() && text("lc_source") != Some("summarization")) {
        tracing::debug!("Ignoring a malformed nested usage event");
        return None;
    }
    if !active_thread_id.is_empty() && thread_id != active_thread_id {
        return None;
    }
    let mut response_metadata = Map::new();
    response_metadata.insert("model_name".into(), Value::from(model));
    response_metadata.insert("model_provider".into(), Value::from(provider));
    let message = UsageMessage {
        usage: Some(usage.clone()),
        id: Some(request_id.to_owned()),
        response_metadata,
        chunk: false,
    };
    let kind = if scope.is_empty() { UsageKind::Offload } else { UsageKind::Subagent };
    let fallback = Fallback {
        model: fallback_model,
        provider: fallback_provider,
        request_metadata: None,
        kind,
    };
    let invocation = text("invocation_id").filter(|s| !s.is_empty());
    record_message_usage(stats, &message, fallback, ledger, None, invocation)
}

/// Python's `format_cost`.
pub fn format_cost(cost_usd: f64) -> String {
    if cost_usd <= 0.0 {
        return "$0.00".into();
    }
    if cost_usd < 0.01 {
        return "<$0.01".into();
    }
    format!("${cost_usd:.2}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chunk(id: &str, usage: Value) -> UsageMessage {
        UsageMessage { usage: Some(usage), id: Some(id.into()), chunk: true, ..Default::default() }
    }

    #[test]
    fn chunks_of_one_request_count_once() {
        let mut stats = SessionStats::default();
        let mut ledger = Ledger::new();
        let fallback = Fallback {
            model: "gpt-4o",
            provider: "openai",
            request_metadata: None,
            kind: UsageKind::Assistant,
        };
        let first = json!({"input_tokens": 10, "output_tokens": 1, "total_tokens": 11});
        let second = json!({"input_tokens": 0, "output_tokens": 5, "total_tokens": 5});
        record_message_usage(&mut stats, &chunk("m", first), fallback, &mut ledger, None, None);
        let delta = record_message_usage(
            &mut stats,
            &chunk("m", second),
            fallback,
            &mut ledger,
            None,
            None,
        );
        assert_eq!(stats.request_count, 1);
        assert_eq!(stats.output_tokens, 6);
        assert_eq!(delta.map(|d| d.output_tokens), Some(5));
        assert_eq!(stats.per_model.len(), 1);
        finalize_recorded_requests(&mut ledger);
        let replay = json!({"input_tokens": 10, "output_tokens": 6, "total_tokens": 16});
        let message = UsageMessage { chunk: false, ..chunk("m", replay) };
        assert!(
            record_message_usage(&mut stats, &message, fallback, &mut ledger, None, None).is_none()
        );
        assert_eq!(stats.request_count, 1);
    }

    #[test]
    fn cost_formats_like_python() {
        assert_eq!(format_cost(0.0), "$0.00");
        assert_eq!(format_cost(0.004), "<$0.01");
        assert_eq!(format_cost(1.234), "$1.23");
        assert_eq!(
            lc_run_uuid("01234567-89ab-cdef-0123-456789abcdef-2").as_deref(),
            Some("01234567-89ab-cdef-0123-456789abcdef")
        );
    }
}
