//! Provider policy and pricing helpers for cold prompt-cache warnings,
//! Python's `cold_cache.py` (with `format_cost_estimate` of
//! `_session_stats.py` and `_compose_openai_reasoning_effort` of
//! `config.py`).

use std::collections::{BTreeSet, HashSet};
use std::sync::{LazyLock, Mutex, PoisonError};

use chrono::{DateTime, Timelike, Utc};
use serde_json::{Map, Value, json};
use sha2::Digest;

use crate::skills::plugins::url::urlparse;

pub use crate::notifications::COLD_CACHE_WARNING_KEY;

/// A known reason to skip a cache prompt, distinct from missing pricing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdCacheSkip {
    /// The cache is still warm.
    Warm,
    /// The prefix is below the provider's cache minimum.
    BelowMinimum,
}

/// A cache-using request's start time and effective cache identity,
/// Python's `CacheActivity`.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheActivity {
    /// UTC ISO request-start time.
    pub requested_at: String,
    /// `provider:model` spec.
    pub model_spec: String,
    /// Endpoint identity (see [`endpoint_cache_identity`]).
    pub endpoint: String,
    /// Cache-identity params, or `None`.
    pub params: Option<Map<String, Value>>,
}

impl CacheActivity {
    /// The checkpoint form.
    pub fn to_value(&self) -> Value {
        json!({
            "requested_at": self.requested_at,
            "model_spec": self.model_spec,
            "endpoint": self.endpoint,
            "params": self.params.clone().map_or(Value::Null, Value::Object),
        })
    }

    /// Python's `same_cache` check: the same model, endpoint and params.
    pub fn same_cache(&self, other: &Self) -> bool {
        self.model_spec == other.model_spec
            && self.endpoint == other.endpoint
            && self.params == other.params
    }
}

/// The activity of the main model request in flight, shared as Python
/// shares the dict: the model-node retry stamps each attempt's start on it,
/// and the recorder checkpoints the last one.
pub type SharedCacheActivity = std::sync::Arc<Mutex<CacheActivity>>;

tokio::task_local! {
    /// Python's `cache_request` context variable: the activity of the main
    /// model request in flight, `None` for subagent requests.
    pub static CACHE_REQUEST: Option<SharedCacheActivity>;
}

/// The activity of the request in flight, Python's `cache_request.get()`.
pub fn current_cache_request() -> Option<SharedCacheActivity> {
    CACHE_REQUEST.try_with(Clone::clone).ok().flatten()
}

/// Python's `parse_cache_activity`: a usable record, or `None`.
pub fn parse_cache_activity(value: &Value) -> Option<CacheActivity> {
    let object = value.as_object()?;
    let timestamp = parse_cache_timestamp(object.get("requested_at"))?;
    let model_spec = object.get("model_spec").and_then(Value::as_str).filter(|s| !s.is_empty())?;
    let endpoint = object.get("endpoint").and_then(Value::as_str).filter(|s| !s.is_empty())?;
    let params = match object.get("params") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => Some(map.clone()),
        Some(_) => return None,
    };
    Some(CacheActivity {
        requested_at: iso_utc(timestamp),
        model_spec: model_spec.to_owned(),
        endpoint: endpoint.to_owned(),
        params,
    })
}

/// How firmly a passed retention window implies the cached prefix is gone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheConfidence {
    /// The window is a documented maximum.
    Expired,
    /// The window is a documented minimum (GPT-5.6+).
    MayBeCold,
}

/// Which pricing treatment a cold request receives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheWriteBucket {
    /// No write surcharge.
    Generic,
    /// A generic cache write (GPT-5.6+).
    GenericWrite,
    /// Anthropic's five-minute ephemeral write.
    FiveMinutes,
}

/// Why a turn is treated as facing a cold prompt cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdCacheReason {
    /// The last request is older than the retention window.
    Idle,
    /// The model or its cache-affecting settings changed.
    IdentityChanged,
    /// There is no usable record of the last request.
    AgeUnknown,
}

/// Invocation params that select or invalidate a provider cache entry.
pub const CACHE_IDENTITY_PARAM_KEYS: [&str; 3] =
    ["prompt_cache_key", "prompt_cache_options", "prompt_cache_retention"];

/// Providers whose reasoning-effort settings participate in cache identity.
const EFFORT_CACHE_IDENTITY_PROVIDERS: [&str; 3] = ["openai", "openai_codex", "anthropic"];

/// Prefixes for Claude models whose cache minimum differs from 1,024.
const ANTHROPIC_MINIMUM_TOKENS: [(&str, u64); 9] = [
    ("claude-opus-5", 512),
    ("claude-fable-5", 512),
    ("claude-mythos-5", 512),
    ("claude-opus-4-7", 2048),
    ("claude-mythos-preview", 2048),
    ("claude-3-5-haiku", 2048),
    ("claude-opus-4-6", 4096),
    ("claude-opus-4-5", 4096),
    ("claude-haiku-4-5", 4096),
];

/// Cache minimum for the Claude models the table does not name.
const ANTHROPIC_DEFAULT_MINIMUM_TOKENS: u64 = 1024;

/// Minimum cacheable prefix OpenAI documents.
const OPENAI_MINIMUM_TOKENS: u64 = 1024;

/// Retention implied by the `cache_control` this stack sends.
pub const ANTHROPIC_MIDDLEWARE_TTL_SECONDS: u64 = 300;

/// Prompt-cache behavior needed to decide and price a warning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptCachePolicy {
    /// Display name of the provider.
    pub provider_name: String,
    /// Retention window in seconds.
    pub window_seconds: u64,
    /// Whether the window is a documented maximum or minimum.
    pub confidence: CacheConfidence,
    /// Smallest prefix the provider caches.
    pub minimum_tokens: u64,
    /// Pricing treatment for the cold request.
    pub write_bucket: CacheWriteBucket,
}

/// Estimated input cost for a cold prefix and its warm-cache delta.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RewarmEstimate {
    /// Input spend to send the prefix uncached.
    pub cold_cost_usd: f64,
    /// How much of the cold cost a warm cache would have saved.
    pub incremental_cost_usd: f64,
}

impl RewarmEstimate {
    /// Python's `__post_init__` validation.
    ///
    /// # Errors
    ///
    /// Non-finite or negative figures, or a delta above the total.
    pub fn new(cold_cost_usd: f64, incremental_cost_usd: f64) -> Result<Self, String> {
        if !cold_cost_usd.is_finite() || !incremental_cost_usd.is_finite() {
            return Err(format!(
                "RewarmEstimate costs must be finite, got cold={}, incremental={}",
                py_float(cold_cost_usd),
                py_float(incremental_cost_usd)
            ));
        }
        if cold_cost_usd < 0.0 || incremental_cost_usd < 0.0 {
            return Err(format!(
                "RewarmEstimate costs must be non-negative, got cold={}, incremental={}",
                py_float(cold_cost_usd),
                py_float(incremental_cost_usd)
            ));
        }
        if incremental_cost_usd > cold_cost_usd {
            return Err(format!(
                "RewarmEstimate incremental cost {} cannot exceed the cold cost {}",
                py_float(incremental_cost_usd),
                py_float(cold_cost_usd)
            ));
        }
        Ok(Self { cold_cost_usd, incremental_cost_usd })
    }
}

/// Validated data needed to render one advisory warning.
#[derive(Debug, Clone, PartialEq)]
pub struct ColdCacheWarning {
    /// The resolved policy.
    pub policy: PromptCachePolicy,
    /// The price estimate.
    pub estimate: RewarmEstimate,
    /// The priced context size.
    pub context_tokens: u64,
    /// Idle seconds; `None` exactly for [`ColdCacheReason::AgeUnknown`].
    pub age_seconds: Option<f64>,
    /// Why the cache is treated as cold.
    pub reason: ColdCacheReason,
}

impl ColdCacheWarning {
    /// Python's `__post_init__`: the `age_seconds`/`reason` pairing.
    ///
    /// # Errors
    ///
    /// When the age does not pair with the reason.
    pub fn new(
        policy: PromptCachePolicy,
        estimate: RewarmEstimate,
        context_tokens: u64,
        age_seconds: Option<f64>,
        reason: ColdCacheReason,
    ) -> Result<Self, String> {
        if age_seconds.is_none() != (reason == ColdCacheReason::AgeUnknown) {
            return Err(format!(
                "ColdCacheWarning age_seconds={} does not pair with reason={}: an age is \
                 required except for 'age_unknown', which must have none",
                age_seconds.map_or_else(|| "None".to_owned(), py_float),
                crate::paths::py_repr(reason_name(reason))
            ));
        }
        Ok(Self { policy, estimate, context_tokens, age_seconds, reason })
    }
}

fn reason_name(reason: ColdCacheReason) -> &'static str {
    match reason {
        ColdCacheReason::Idle => "idle",
        ColdCacheReason::IdentityChanged => "identity_changed",
        ColdCacheReason::AgeUnknown => "age_unknown",
    }
}

/// Python's `repr` of a float.
fn py_float(value: f64) -> String {
    if value.is_nan() {
        "nan".into()
    } else if value.is_infinite() {
        if value > 0.0 { "inf".into() } else { "-inf".into() }
    } else if value.fract() == 0.0 && value.abs() < 1e16 {
        format!("{value:.1}")
    } else {
        format!("{value}")
    }
}

/// Python's `debug_stand_in_policy`.
pub fn debug_stand_in_policy() -> PromptCachePolicy {
    PromptCachePolicy {
        provider_name: "Anthropic".into(),
        window_seconds: ANTHROPIC_MIDDLEWARE_TTL_SECONDS,
        confidence: CacheConfidence::Expired,
        minimum_tokens: ANTHROPIC_DEFAULT_MINIMUM_TOKENS,
        write_bucket: CacheWriteBucket::FiveMinutes,
    }
}

/// Python's `_opaque_digest`: the first 16 hex digits of SHA-256.
fn opaque_digest(value: &str) -> String {
    let digest = sha2::Sha256::digest(value.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    hex[..16].to_owned()
}

fn default_port(scheme: &str) -> Option<u32> {
    match scheme {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }
}

/// `urlsplit` drops tabs and newlines before parsing.
fn unsafe_stripped(url: &str) -> String {
    url.chars().filter(|c| !matches!(c, '\t' | '\r' | '\n')).collect()
}

/// Python's `_normalized_endpoint_cache_identity`; `Err` for Python's
/// `ValueError`.
fn normalized_endpoint_cache_identity(base_url: &str) -> Result<Option<String>, String> {
    let parsed = urlparse(&unsafe_stripped(base_url))?;
    let Some(host) = parsed.hostname() else { return Ok(None) };
    if !matches!(parsed.scheme.as_str(), "http" | "https") {
        return Ok(None);
    }
    let scheme = parsed.scheme.to_lowercase();
    let hostname = host.to_lowercase();
    let hostname = hostname.strip_suffix('.').unwrap_or(&hostname).to_owned();
    let port = parsed.port()?;
    let mut authority = if hostname.contains(':') { format!("[{hostname}]") } else { hostname };
    if let Some(port) = port
        && Some(port) != default_port(&scheme)
    {
        authority = format!("{authority}:{port}");
    }
    let path = parsed.path.trim_end_matches('/');
    let query = if parsed.query.is_empty() {
        String::new()
    } else {
        format!("?{}", opaque_digest(&parsed.query))
    };
    Ok(Some(format!("{scheme}://{authority}{path}{query}")))
}

/// Python's `endpoint_cache_identity`: a stable, checkpoint-safe identity
/// of the endpoint that owns a prompt cache.
pub fn endpoint_cache_identity(base_url: Option<&str>) -> String {
    let Some(stripped) = base_url.map(str::trim).filter(|s| !s.is_empty()) else {
        return "default".into();
    };
    match normalized_endpoint_cache_identity(stripped) {
        Ok(Some(normalized)) => normalized,
        _ => format!("invalid:{}", opaque_digest(stripped)),
    }
}

/// Python's `_official_endpoint`.
fn official_endpoint(base_url: Option<&str>, hostname: &str) -> bool {
    let Some(base_url) = base_url.filter(|b| !b.is_empty()) else { return true };
    match urlparse(&unsafe_stripped(base_url)) {
        Err(_) => {
            tracing::warn!(
                "Could not parse configured base URL {}; treating it as a custom endpoint, which \
                 disables prompt-cache warnings for this provider",
                crate::paths::py_repr(base_url)
            );
            false
        }
        Ok(parsed) => {
            matches!(parsed.scheme.as_str(), "http" | "https")
                && parsed.hostname().as_deref() == Some(hostname)
        }
    }
}

/// Python's `_endpoint_hostname`.
fn endpoint_hostname(base_url: &str) -> Option<String> {
    let parsed = urlparse(&unsafe_stripped(base_url)).ok()?;
    if !matches!(parsed.scheme.as_str(), "http" | "https") {
        return None;
    }
    let host = parsed.hostname()?;
    if host != host.trim() {
        return None;
    }
    let lower = host.to_lowercase();
    let normalized = lower.strip_suffix('.').unwrap_or(&lower);
    (!normalized.is_empty()).then(|| normalized.to_owned())
}

static TRUSTED_LABEL: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| regex::Regex::new(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$").ok());

/// Python's `_trusted_host_shape_ok`.
fn trusted_host_shape_ok(host: &str) -> bool {
    let Some(label) = TRUSTED_LABEL.as_ref() else { return false };
    host.split('.').all(|part| label.is_match(part))
}

/// Python's `_trusted_entry_hostname`: one configured trust entry reduced to
/// a hostname, or `None` when unusable.
pub fn trusted_entry_hostname(entry: &Value) -> Option<String> {
    let entry = entry.as_str()?;
    if entry.trim().is_empty() {
        return None;
    }
    let mut candidate = entry.trim().to_owned();
    if candidate.chars().any(char::is_whitespace) {
        return None;
    }
    if !candidate.contains("://") {
        candidate = format!("https://{candidate}");
    }
    let parsed = urlparse(&candidate).ok()?;
    let port = parsed.port().ok()?;
    if parsed.netloc.contains('@') {
        return None;
    }
    let scheme = parsed.scheme.to_lowercase();
    if let Some(port) = port
        && Some(port) != default_port(&scheme)
    {
        return None;
    }
    let host = endpoint_hostname(&candidate)?;
    trusted_host_shape_ok(&host).then_some(host)
}

/// Python's `_LOGGED_DIAGNOSTICS`.
static LOGGED_DIAGNOSTICS: LazyLock<Mutex<HashSet<String>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// Python's `_MAX_LOGGED_DIAGNOSTICS`.
const MAX_LOGGED_DIAGNOSTICS: usize = 64;

#[derive(Clone, Copy)]
enum Level {
    Info,
    Warning,
}

/// Python's `_log_once`.
fn log_once(level: Level, formatted: String) {
    {
        let mut logged = LOGGED_DIAGNOSTICS.lock().unwrap_or_else(PoisonError::into_inner);
        if logged.contains(&formatted) {
            return;
        }
        if logged.len() >= MAX_LOGGED_DIAGNOSTICS {
            logged.clear();
        }
        logged.insert(formatted.clone());
    }
    match level {
        Level::Info => tracing::info!("{formatted}"),
        Level::Warning => tracing::warn!("{formatted}"),
    }
}

/// Python's `type(value).__name__` of a JSON value.
fn py_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python's `repr` of a JSON value.
fn py_value_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(s) => crate::paths::py_repr(s),
        Value::Number(n) => {
            n.as_f64().filter(|_| n.is_f64()).map_or_else(|| n.to_string(), py_float)
        }
        Value::Array(items) => {
            format!("[{}]", items.iter().map(py_value_repr).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", crate::paths::py_repr(k), py_value_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python's `load_trusted_cache_endpoints(config)`: the hostnames of
/// `[warnings].trusted_cache_endpoints` in a parsed config table.
pub fn load_trusted_cache_endpoints(config: &Value) -> BTreeSet<String> {
    let empty = Value::Object(Map::new());
    let section = config.get("warnings").unwrap_or(&empty);
    let Some(section) = section.as_object() else {
        log_once(
            Level::Warning,
            format!(
                "Ignoring [warnings] in config.toml (expected a table, got {})",
                py_type_name(section)
            ),
        );
        return BTreeSet::new();
    };
    let entries = match section.get("trusted_cache_endpoints") {
        None => return BTreeSet::new(),
        Some(Value::Array(items)) if items.is_empty() => return BTreeSet::new(),
        Some(Value::Array(items)) => items,
        Some(other) => {
            log_once(
                Level::Warning,
                format!(
                    "Ignoring [warnings].trusted_cache_endpoints in config.toml (expected a list \
                     of hostnames, got {})",
                    py_type_name(other)
                ),
            );
            return BTreeSet::new();
        }
    };
    let mut hosts = BTreeSet::new();
    for entry in entries {
        match trusted_entry_hostname(entry) {
            Some(host) => {
                hosts.insert(host);
            }
            None => log_once(
                Level::Warning,
                format!(
                    "Ignoring [warnings].trusted_cache_endpoints entry {} in config.toml \
                     (expected a bare hostname or http(s) URL, with no user:password prefix; \
                     trust is matched on the host alone, so a non-default port cannot be honored \
                     -- drop it only if you mean to trust that host on every port)",
                    py_value_repr(entry)
                ),
            ),
        }
    }
    if !hosts.is_empty() {
        let joined = hosts.iter().cloned().collect::<Vec<_>>().join(", ");
        log_once(Level::Info, format!("Trusting cache endpoints: {joined}"));
    }
    hosts
}

/// Python's `load_trusted_cache_endpoints()` with the resolved option
/// value: `None` (unset) reads as an empty list.
pub fn trusted_cache_endpoints_from_option(value: Option<&Value>) -> BTreeSet<String> {
    let entries = value.filter(|v| !v.is_null()).cloned().unwrap_or_else(|| json!([]));
    load_trusted_cache_endpoints(&json!({"warnings": {"trusted_cache_endpoints": entries}}))
}

/// Python's `_effective_model_name`.
fn effective_model_name(provider: &str, model_name: &str) -> Option<String> {
    let Some((prefix, remainder)) = model_name.split_once('/') else {
        return Some(model_name.to_owned());
    };
    if prefix.trim().to_lowercase() != provider.trim().to_lowercase() || remainder.trim().is_empty()
    {
        return None;
    }
    Some(remainder.trim().to_owned())
}

/// Python's `_openai_uses_thirty_minute_cache`.
fn openai_uses_thirty_minute_cache(model_name: &str) -> bool {
    let lower = model_name.to_lowercase();
    let Some(rest) = lower.strip_prefix("gpt-") else { return false };
    let major: String = rest.chars().take_while(char::is_ascii_digit).collect();
    let Ok(major_n) = major.parse::<u64>() else { return false };
    let after = &rest[major.len()..];
    let minor_n = after
        .strip_prefix('.')
        .map(|m| m.chars().take_while(char::is_ascii_digit).collect::<String>())
        .filter(|m| !m.is_empty())
        .and_then(|m| m.parse::<u64>().ok())
        .unwrap_or(0);
    (major_n, minor_n) >= (5, 6)
}

/// Python's `_anthropic_minimum_tokens`.
fn anthropic_minimum_tokens(model_name: &str) -> u64 {
    let normalized = model_name.to_lowercase();
    ANTHROPIC_MINIMUM_TOKENS
        .iter()
        .find(|(prefix, _)| normalized.starts_with(prefix))
        .map_or(ANTHROPIC_DEFAULT_MINIMUM_TOKENS, |(_, minimum)| *minimum)
}

/// Python's `resolve_prompt_cache_policy`: the documented cache policy of
/// one effective model invocation, or `None` when retention cannot be
/// resolved safely.
pub fn resolve_prompt_cache_policy(
    model_spec: &str,
    model_params: Option<&Map<String, Value>>,
    base_url: Option<&str>,
    trusted_endpoints: Option<&[String]>,
) -> Option<PromptCachePolicy> {
    let (provider, model_name) = model_spec.split_once(':')?;
    let provider = provider.trim().to_lowercase();
    let model_name = model_name.trim();
    if model_name.is_empty() {
        return None;
    }
    let trusted: BTreeSet<String> = trusted_endpoints
        .unwrap_or_default()
        .iter()
        .filter_map(|entry| trusted_entry_hostname(&Value::String(entry.clone())))
        .collect();
    let Some(effective_model) = effective_model_name(&provider, model_name) else {
        let (name, prov) = (crate::paths::py_repr(model_name), crate::paths::py_repr(&provider));
        if trusted.is_empty() {
            log_once(
                Level::Info,
                format!(
                    "No cold-cache policy: model {name} does not stay in the {prov} wire format, \
                     so the provider's documented cache retention cannot be assumed for it"
                ),
            );
        } else {
            log_once(
                Level::Warning,
                format!(
                    "No cold-cache policy: model {name} does not stay in the {prov} wire format, \
                     so the provider's documented cache retention cannot be assumed even on a \
                     trusted endpoint"
                ),
            );
        }
        return None;
    };
    let endpoint_ok = |official: &str| -> bool {
        if official_endpoint(base_url, official) {
            return true;
        }
        let actual = base_url.filter(|b| !b.is_empty()).and_then(endpoint_hostname);
        if !trusted.is_empty() && actual.as_ref().is_some_and(|h| trusted.contains(h)) {
            return true;
        }
        let shown = actual.unwrap_or_else(|| "(unparseable)".into());
        if !trusted.is_empty() {
            let set = trusted.iter().map(|h| crate::paths::py_repr(h)).collect::<Vec<_>>();
            log_once(
                Level::Warning,
                format!(
                    "No cold-cache policy: endpoint host {} is neither {official} nor in the \
                     trusted set [{}] (see [warnings].trusted_cache_endpoints)",
                    crate::paths::py_repr(&shown),
                    set.join(", ")
                ),
            );
            return false;
        }
        tracing::debug!(
            "No cache policy: endpoint host {} is not {official} and no endpoints are trusted",
            crate::paths::py_repr(&shown)
        );
        false
    };
    if provider == "anthropic" {
        if !endpoint_ok("api.anthropic.com") {
            return None;
        }
        return Some(PromptCachePolicy {
            provider_name: "Anthropic".into(),
            window_seconds: ANTHROPIC_MIDDLEWARE_TTL_SECONDS,
            confidence: CacheConfidence::Expired,
            minimum_tokens: anthropic_minimum_tokens(&effective_model),
            write_bucket: CacheWriteBucket::FiveMinutes,
        });
    }
    if provider != "openai" || !endpoint_ok("api.openai.com") {
        return None;
    }
    if openai_uses_thirty_minute_cache(&effective_model) {
        return Some(PromptCachePolicy {
            provider_name: "OpenAI".into(),
            window_seconds: 1800,
            confidence: CacheConfidence::MayBeCold,
            minimum_tokens: OPENAI_MINIMUM_TOKENS,
            write_bucket: CacheWriteBucket::GenericWrite,
        });
    }
    let window = match model_params.and_then(|p| p.get("prompt_cache_retention")) {
        Some(Value::String(s)) if s == "in_memory" => Some(3600),
        Some(Value::String(s)) if s == "24h" => Some(86400),
        _ => None,
    }?;
    Some(PromptCachePolicy {
        provider_name: "OpenAI".into(),
        window_seconds: window,
        confidence: CacheConfidence::Expired,
        minimum_tokens: OPENAI_MINIMUM_TOKENS,
        write_bucket: CacheWriteBucket::Generic,
    })
}

/// Python's `_EFFORT_IDENTITY_KEY`.
const EFFORT_IDENTITY_KEY: &str = "reasoning_effort";

/// Python's `_effort_identity_entries`.
fn effort_identity_entries(params: &Map<String, Value>, provider: &str) -> Option<Value> {
    for path in crate::reasoning_effort::effort_paths(provider) {
        match path.as_slice() {
            [key] => {
                if let Some(value) = params.get(*key).filter(|v| !v.is_null()) {
                    return Some(value.clone());
                }
            }
            [container, key] => {
                if let Some(value) = params
                    .get(*container)
                    .and_then(Value::as_object)
                    .and_then(|nested| nested.get(*key))
                    .filter(|v| !v.is_null())
                {
                    return Some(value.clone());
                }
            }
            _ => {}
        }
    }
    None
}

/// Python's `cache_identity_params`: the params that participate in
/// prompt-cache identity.
pub fn cache_identity_params(
    model_params: Option<&Map<String, Value>>,
    model_spec: Option<&str>,
) -> Map<String, Value> {
    let Some(params) = model_params.filter(|p| !p.is_empty()) else { return Map::new() };
    let mut result: Map<String, Value> = params
        .iter()
        .filter(|(key, _)| CACHE_IDENTITY_PARAM_KEYS.contains(&key.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    if let Some(spec) = model_spec.filter(|s| !s.is_empty()) {
        let provider = spec.split(':').next().unwrap_or_default().trim().to_lowercase();
        if EFFORT_CACHE_IDENTITY_PROVIDERS.contains(&provider.as_str())
            && let Some(effort) = effort_identity_entries(params, &provider)
        {
            result.insert(EFFORT_IDENTITY_KEY.into(), effort);
        }
    }
    result
}

/// Python's `_compose_openai_reasoning_effort`: a session effort override
/// composed with an OpenAI `reasoning` mapping.
pub fn compose_openai_reasoning_effort(
    provider: &str,
    kwargs: &Map<String, Value>,
    effort_override: Option<&Value>,
    reasoning_override: Option<&Value>,
) -> Map<String, Value> {
    let Some(Value::String(effort)) = effort_override else { return kwargs.clone() };
    if !matches!(provider, "openai" | "openai_codex") {
        return kwargs.clone();
    }
    let Some(Value::Object(reasoning)) = kwargs.get("reasoning") else { return kwargs.clone() };
    let mut composed = kwargs.clone();
    if reasoning_override.and_then(Value::as_object).is_some_and(|r| r.contains_key("effort")) {
        composed.shift_remove("reasoning_effort");
        return composed;
    }
    let mut merged = reasoning.clone();
    merged.insert("effort".into(), Value::String(effort.clone()));
    composed.insert("reasoning".into(), Value::Object(merged));
    composed.shift_remove("reasoning_effort");
    composed
}

/// The effective model settings of a main-model invocation: Python's
/// `get_effective_kwargs` result (configured params, `base_url` and the
/// runtime overrides) and the runtime overrides on their own
/// (`_model_params_override` / the context's `model_params`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EffectiveModel {
    /// `provider:model`.
    pub spec: String,
    /// The constructor parameters in effect, `base_url` included.
    pub effective: Map<String, Value>,
    /// The runtime overrides alone.
    pub overrides: Map<String, Value>,
}

impl EffectiveModel {
    /// The lowercased provider of the spec.
    pub fn provider(&self) -> String {
        self.spec.split(':').next().unwrap_or_default().trim().to_lowercase()
    }

    /// Python's composed `current_params` (`_compose_openai_reasoning_effort`
    /// over the effective kwargs).
    pub fn current_params(&self) -> Map<String, Value> {
        compose_openai_reasoning_effort(
            &self.provider(),
            &self.effective,
            self.overrides.get("reasoning_effort"),
            self.overrides.get("reasoning"),
        )
    }

    /// The resolved `base_url`, when it is a string.
    pub fn base_url(&self) -> Option<String> {
        self.effective.get("base_url").and_then(Value::as_str).map(str::to_owned)
    }

    /// Python's `_cache_endpoint_identity`.
    pub fn endpoint_identity(&self) -> String {
        if !self.spec.contains(':') {
            return endpoint_cache_identity(None);
        }
        endpoint_cache_identity(self.base_url().as_deref())
    }

    /// Python's `_effective_cache_params`.
    pub fn cache_params(&self) -> Option<Map<String, Value>> {
        let mut params = self.current_params();
        params.shift_remove("base_url");
        let result = cache_identity_params(Some(&params), Some(&self.spec));
        (!result.is_empty()).then_some(result)
    }
}

/// Python's `estimate_rewarm_cost`: the cold input spend and the
/// incremental cost over a cache hit.
pub fn estimate_rewarm_cost(
    context_tokens: u64,
    model_spec: &str,
    policy: &PromptCachePolicy,
) -> Option<RewarmEstimate> {
    if context_tokens < policy.minimum_tokens {
        return None;
    }
    let (provider, model_name) = model_spec.split_once(':')?;
    let (provider, model_name) = (provider.trim(), model_name.trim());
    if provider.is_empty() || model_name.is_empty() {
        return None;
    }
    let model_name = effective_model_name(provider, model_name)?;
    let warm = json!({
        "input_tokens": context_tokens,
        "output_tokens": 0,
        "total_tokens": context_tokens,
        "input_token_details": {"cache_read": context_tokens},
    });
    let mut cold = json!({
        "input_tokens": context_tokens,
        "output_tokens": 0,
        "total_tokens": context_tokens,
    });
    match policy.write_bucket {
        CacheWriteBucket::FiveMinutes => {
            cold["input_token_details"] = json!({"ephemeral_5m_input_tokens": context_tokens});
        }
        CacheWriteBucket::GenericWrite => {
            cold["input_token_details"] = json!({"cache_write": context_tokens});
        }
        CacheWriteBucket::Generic => {}
    }
    let warm_cost = crate::cost_tracking::estimate_cost(Some(&warm), &model_name, provider)?;
    let cold_cost = crate::cost_tracking::estimate_cost(Some(&cold), &model_name, provider)?;
    if !warm_cost.is_finite() || !cold_cost.is_finite() {
        tracing::warn!(
            "Skipping cold-cache warning: {model_spec} priced to a non-finite value (warm={}, \
             cold={}), which is a pricing-catalog defect",
            py_float(warm_cost),
            py_float(cold_cost)
        );
        return None;
    }
    let cold = cold_cost.max(0.0);
    let warm = warm_cost.max(0.0);
    RewarmEstimate::new(cold, (cold - warm).max(0.0)).ok()
}

/// Python's `datetime.isoformat()` of a UTC time.
pub fn iso_utc(time: DateTime<Utc>) -> String {
    if time.nanosecond() / 1000 == 0 {
        time.format("%Y-%m-%dT%H:%M:%S+00:00").to_string()
    } else {
        time.format("%Y-%m-%dT%H:%M:%S%.6f+00:00").to_string()
    }
}

/// Python's `parse_cache_timestamp`: an aware ISO timestamp in UTC, or
/// `None` for a malformed or naive value.
pub fn parse_cache_timestamp(value: Option<&Value>) -> Option<DateTime<Utc>> {
    let text = value?.as_str()?;
    if text.trim().is_empty() {
        return None;
    }
    DateTime::parse_from_rfc3339(text).ok().map(|t| t.with_timezone(&Utc))
}

/// Python's `format_cache_age`.
pub fn format_cache_age(seconds: f64) -> String {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let seconds = if seconds.is_finite() && seconds > 0.0 { seconds as u64 } else { 0 };
    let (hours, remainder) = (seconds / 3600, seconds % 3600);
    let minutes = remainder / 60;
    if hours > 0 {
        if minutes > 0 { format!("{hours}h {minutes}m") } else { format!("{hours}h") }
    } else {
        format!("{minutes}m")
    }
}

/// Python's `format_cache_window`.
pub fn format_cache_window(seconds: u64) -> String {
    if seconds.is_multiple_of(3600) {
        format!("{}h", seconds / 3600)
    } else {
        format!("{}m", seconds / 60)
    }
}

/// `Decimal(str(value)).quantize(Decimal(10) ** -places, ROUND_CEILING)`
/// for a positive value: the digits and the number of decimal places.
fn ceil_quantize(value: f64, places: i32) -> Option<(u128, i32)> {
    let text = format!("{value}");
    let (int_part, frac_part) = text.split_once('.').unwrap_or((&text, ""));
    let digits: u128 = format!("{int_part}{frac_part}").parse().ok()?;
    let scale = i32::try_from(frac_part.len()).ok()?;
    if places >= scale {
        let factor = 10u128.checked_pow(u32::try_from(places - scale).ok()?)?;
        return Some((digits.checked_mul(factor)?, places));
    }
    let divisor = 10u128.checked_pow(u32::try_from(scale - places).ok()?)?;
    let mut quotient = digits / divisor;
    if !digits.is_multiple_of(divisor) {
        quotient += 1;
    }
    Some((quotient, places))
}

/// Renders `digits * 10^-places` with `decimals` decimal places (exact).
fn render_decimal(digits: u128, places: i32, decimals: i32) -> Option<String> {
    let (digits, places) = if places < 0 {
        (digits.checked_mul(10u128.checked_pow(u32::try_from(-places).ok()?)?)?, 0)
    } else {
        (digits, places)
    };
    let (digits, places) = if decimals > places {
        (digits.checked_mul(10u128.checked_pow(u32::try_from(decimals - places).ok()?)?)?, decimals)
    } else {
        // Only zeros are dropped (the rounded value has fewer digits).
        let drop = 10u128.checked_pow(u32::try_from(places - decimals).ok()?)?;
        (digits / drop, decimals)
    };
    let text = digits.to_string();
    let places = usize::try_from(places).ok()?;
    if places == 0 {
        return Some(text);
    }
    let padded = format!("{text:0>width$}", width = places + 1);
    let (int_part, frac) = padded.split_at(padded.len() - places);
    Some(format!("{int_part}.{frac}"))
}

/// Python's `format_cost_estimate`: a speculative USD cost as a rounded,
/// approximate upper bound (`~$0.62`, `~$12`).
pub fn format_cost_estimate(cost_usd: f64) -> String {
    if cost_usd <= 0.0 || cost_usd.is_nan() {
        return "$0.00".into();
    }
    if cost_usd < 0.01 {
        return "<$0.01".into();
    }
    let fallback = || format!("~${cost_usd:.2}");
    if cost_usd < 0.1 {
        return ceil_quantize(cost_usd, 2)
            .and_then(|(digits, places)| render_decimal(digits, places, 2))
            .map_or_else(fallback, |text| format!("~${text}"));
    }
    #[allow(clippy::cast_possible_truncation)]
    let exponent = cost_usd.log10().floor() as i32;
    let Some((digits, places)) = ceil_quantize(cost_usd, 1 - exponent) else { return fallback() };
    // `normalize().adjusted()`: the position of the leading digit.
    #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
    let adjusted = digits.to_string().len() as i32 - 1 - places;
    let decimals = (1 - adjusted).max(0);
    render_decimal(digits, places, decimals).map_or_else(fallback, |text| format!("~${text}"))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn params(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap()
    }

    #[test]
    fn anthropic_policy_uses_the_middleware_ttl_and_model_minimums() {
        let policy =
            resolve_prompt_cache_policy("anthropic:claude-sonnet-4-5", None, None, None).unwrap();
        assert_eq!(policy.provider_name, "Anthropic");
        assert_eq!(policy.window_seconds, 300);
        assert_eq!(policy.confidence, CacheConfidence::Expired);
        assert_eq!(policy.minimum_tokens, 1024);
        assert_eq!(policy.write_bucket, CacheWriteBucket::FiveMinutes);
        for (model, minimum) in [
            ("claude-opus-5", 512),
            ("claude-fable-5-x", 512),
            ("claude-mythos-5", 512),
            ("claude-opus-4-7", 2048),
            ("claude-mythos-preview", 2048),
            ("claude-3-5-haiku-latest", 2048),
            ("claude-opus-4-6", 4096),
            ("CLAUDE-OPUS-4-5", 4096),
            ("claude-haiku-4-5-20251001", 4096),
            ("claude-sonnet-4-6", 1024),
        ] {
            let policy =
                resolve_prompt_cache_policy(&format!("anthropic:{model}"), None, None, None)
                    .unwrap();
            assert_eq!(policy.minimum_tokens, minimum, "{model}");
        }
        // A same-provider prefix is stripped; a crossing resolves nothing.
        let policy =
            resolve_prompt_cache_policy("anthropic:anthropic/claude-opus-4-6", None, None, None)
                .unwrap();
        assert_eq!(policy.minimum_tokens, 4096);
        assert!(
            resolve_prompt_cache_policy("openai:anthropic/claude-x", None, None, None).is_none()
        );
        assert!(resolve_prompt_cache_policy("openai:openai/", None, None, None).is_none());
        assert!(resolve_prompt_cache_policy("claude", None, None, None).is_none());
        assert!(resolve_prompt_cache_policy("anthropic: ", None, None, None).is_none());
    }

    #[test]
    fn openai_policy_by_model_version_and_retention() {
        for model in ["gpt-5.6", "GPT-5.6-mini", "gpt-6", "gpt-5.10", "gpt-7.0"] {
            let policy =
                resolve_prompt_cache_policy(&format!("openai:{model}"), None, None, None).unwrap();
            assert_eq!(policy.window_seconds, 1800, "{model}");
            assert_eq!(policy.confidence, CacheConfidence::MayBeCold);
            assert_eq!(policy.write_bucket, CacheWriteBucket::GenericWrite);
            assert_eq!(policy.minimum_tokens, 1024);
        }
        for model in ["gpt-5.5", "gpt-5", "gpt-4o", "o3"] {
            assert!(
                resolve_prompt_cache_policy(&format!("openai:{model}"), None, None, None).is_none(),
                "{model}"
            );
        }
        let memory = params(json!({"prompt_cache_retention": "in_memory"}));
        let policy =
            resolve_prompt_cache_policy("openai:gpt-4o", Some(&memory), None, None).unwrap();
        assert_eq!((policy.window_seconds, policy.confidence), (3600, CacheConfidence::Expired));
        assert_eq!(policy.write_bucket, CacheWriteBucket::Generic);
        let day = params(json!({"prompt_cache_retention": "24h"}));
        let policy = resolve_prompt_cache_policy("openai:gpt-4o", Some(&day), None, None).unwrap();
        assert_eq!(policy.window_seconds, 86400);
        assert!(resolve_prompt_cache_policy("google_genai:gemini-3", None, None, None).is_none());
    }

    #[test]
    fn endpoints_must_be_official_or_trusted() {
        let spec = "anthropic:claude-sonnet-4-5";
        assert!(
            resolve_prompt_cache_policy(spec, None, Some("https://API.anthropic.com/v1"), None)
                .is_some()
        );
        assert!(
            resolve_prompt_cache_policy(spec, None, Some("https://gw.example.com"), None).is_none()
        );
        let trusted = vec!["https://gw.example.com:443/v1".to_owned()];
        assert!(
            resolve_prompt_cache_policy(
                spec,
                None,
                Some("https://gw.example.com./x"),
                Some(&trusted)
            )
            .is_some()
        );
        assert!(
            resolve_prompt_cache_policy(
                spec,
                None,
                Some("https://a.gw.example.com"),
                Some(&trusted)
            )
            .is_none()
        );
    }

    #[test]
    fn trusted_entries_are_validated() {
        let host = |s: &str| trusted_entry_hostname(&json!(s));
        assert_eq!(host("GW.Example.com."), Some("gw.example.com".into()));
        assert_eq!(host("http://gw.example.com:80/v1"), Some("gw.example.com".into()));
        assert_eq!(host("10.0.0.1"), Some("10.0.0.1".into()));
        for bad in [
            "",
            "  ",
            "gw.example.com:8443",
            "api.anthropic.com@evil.example",
            "smith..langchain.com",
            "a.-b.com",
            "not a url",
            "smith.langchain,com",
            "ftp://gw.example.com",
            "https://[::1]",
        ] {
            assert_eq!(host(bad), None, "{bad}");
        }
        assert_eq!(trusted_entry_hostname(&json!(5)), None);
        let loaded = load_trusted_cache_endpoints(
            &json!({"warnings": {"trusted_cache_endpoints": ["b.example", "bad host", "A.example"]}}),
        );
        assert_eq!(loaded.into_iter().collect::<Vec<_>>(), vec!["a.example", "b.example"]);
        assert!(load_trusted_cache_endpoints(&json!({"warnings": "off"})).is_empty());
        assert!(
            load_trusted_cache_endpoints(&json!({"warnings": {"trusted_cache_endpoints": "x"}}))
                .is_empty()
        );
        assert!(trusted_cache_endpoints_from_option(None).is_empty());
    }

    #[test]
    fn bracketed_hosts_are_validated_like_urlsplit() {
        assert_eq!(
            endpoint_cache_identity(Some("https://[::1]:8080/v1/")),
            "https://[::1]:8080/v1"
        );
        assert_eq!(endpoint_cache_identity(Some("HTTPS://[FE80::1]/")), "https://[fe80::1]");
        // Python's `_check_bracketed_host` and `_check_bracketed_netloc`
        // raise `ValueError`: the identity is a digest.
        for bad in [
            "https://[1.2.3.4]/v1",
            "https://[not-an-ip]/",
            "https://x[::1]/",
            "https://[::1]x/",
            "https://[v1]/",
        ] {
            assert!(endpoint_cache_identity(Some(bad)).starts_with("invalid:"), "{bad}");
        }
        assert_eq!(endpoint_cache_identity(Some("https://[v1.fe]/")), "https://v1.fe");
        // `urlsplit` strips leading C0 controls and removes tabs and newlines.
        assert_eq!(
            endpoint_cache_identity(Some("\u{1}https://api.exa\tmple.com/")),
            "https://api.example.com"
        );
        assert_eq!(trusted_entry_hostname(&json!("[::1]")), None);
        assert_eq!(trusted_entry_hostname(&json!("https://[1.2.3.4]")), None);
    }

    #[test]
    fn endpoint_identity_normalizes_and_digests() {
        assert_eq!(endpoint_cache_identity(None), "default");
        assert_eq!(endpoint_cache_identity(Some("  ")), "default");
        assert_eq!(
            endpoint_cache_identity(Some("HTTPS://API.Example.COM.:443/v1/")),
            "https://api.example.com/v1"
        );
        assert_eq!(
            endpoint_cache_identity(Some("http://user:pw@host:8080/Path;p#frag")),
            "http://host:8080/Path"
        );
        assert_eq!(endpoint_cache_identity(Some("https://[::1]:8080")), "https://[::1]:8080");
        let digest = opaque_digest("api-key=secret");
        assert_eq!(digest.len(), 16);
        assert_eq!(
            endpoint_cache_identity(Some("https://h/x?api-key=secret")),
            format!("https://h/x?{digest}")
        );
        // sha256("abc") = ba7816bf8f01cfea...
        assert_eq!(opaque_digest("abc"), "ba7816bf8f01cfea");
        assert_eq!(
            endpoint_cache_identity(Some("sk-secret")),
            format!("invalid:{}", opaque_digest("sk-secret"))
        );
        assert_eq!(
            endpoint_cache_identity(Some("https://h:99999")),
            format!("invalid:{}", opaque_digest("https://h:99999"))
        );
        assert!(endpoint_cache_identity(Some("https://[::1")).starts_with("invalid:"));
    }

    #[test]
    fn cache_identity_projects_cache_keys_and_effort() {
        let all = params(json!({
            "prompt_cache_key": "k",
            "temperature": 0,
            "reasoning": {"effort": "high", "summary": "auto"},
            "reasoning_effort": "low",
            "cache_control": {"ttl": "1h"},
        }));
        assert_eq!(
            Value::Object(cache_identity_params(Some(&all), Some("openai:gpt-5.6"))),
            json!({"prompt_cache_key": "k", "reasoning_effort": "high"})
        );
        assert_eq!(
            Value::Object(cache_identity_params(Some(&all), Some("google_genai:x"))),
            json!({"prompt_cache_key": "k"})
        );
        assert_eq!(
            Value::Object(cache_identity_params(Some(&all), None)),
            json!({"prompt_cache_key": "k"})
        );
        let anthropic = params(json!({"output_config": {"effort": "max"}}));
        assert_eq!(
            Value::Object(cache_identity_params(Some(&anthropic), Some("anthropic:c"))),
            json!({"reasoning_effort": "max"})
        );
        assert!(cache_identity_params(None, Some("openai:x")).is_empty());
    }

    #[test]
    fn compose_effort_and_effective_params() {
        let kwargs = params(json!({"reasoning": {"summary": "auto"}, "reasoning_effort": "low"}));
        let composed =
            compose_openai_reasoning_effort("openai", &kwargs, Some(&json!("high")), None);
        assert_eq!(
            Value::Object(composed),
            json!({"reasoning": {"summary": "auto", "effort": "high"}})
        );
        let kept = compose_openai_reasoning_effort(
            "openai",
            &kwargs,
            Some(&json!("high")),
            Some(&json!({"effort": "x"})),
        );
        assert_eq!(Value::Object(kept), json!({"reasoning": {"summary": "auto"}}));
        assert_eq!(
            compose_openai_reasoning_effort("anthropic", &kwargs, Some(&json!("high")), None),
            kwargs
        );
        let model = EffectiveModel {
            spec: "openai:gpt-5.6".into(),
            effective: params(json!({
                "base_url": "https://api.openai.com/v1/",
                "prompt_cache_retention": "24h",
                "temperature": 1,
            })),
            overrides: Map::new(),
        };
        assert_eq!(model.endpoint_identity(), "https://api.openai.com/v1");
        assert_eq!(
            model.cache_params().map(Value::Object),
            Some(json!({"prompt_cache_retention": "24h"}))
        );
        let bare = EffectiveModel { spec: "anthropic:c".into(), ..Default::default() };
        assert_eq!(bare.endpoint_identity(), "default");
        assert_eq!(bare.cache_params(), None);
    }

    #[test]
    fn rewarm_cost_prices_through_the_catalog() {
        let policy =
            resolve_prompt_cache_policy("anthropic:claude-sonnet-4-5", None, None, None).unwrap();
        // $3/M input, $3.75/M 5-minute writes, $0.30/M reads.
        let estimate =
            estimate_rewarm_cost(100_000, "anthropic:claude-sonnet-4-5", &policy).unwrap();
        assert!((estimate.cold_cost_usd - 0.375).abs() < 1e-9, "{estimate:?}");
        assert!((estimate.incremental_cost_usd - 0.345).abs() < 1e-9, "{estimate:?}");
        assert!(estimate_rewarm_cost(1023, "anthropic:claude-sonnet-4-5", &policy).is_none());
        assert!(estimate_rewarm_cost(100_000, "anthropic:no-such-model-xyz", &policy).is_none());
        assert!(estimate_rewarm_cost(100_000, "openai:anthropic/claude", &policy).is_none());
        let debug = debug_stand_in_policy();
        assert_eq!((debug.window_seconds, debug.minimum_tokens), (300, 1024));
    }

    #[test]
    fn estimates_and_warnings_validate() {
        assert!(RewarmEstimate::new(f64::NAN, 0.0).is_err());
        assert!(RewarmEstimate::new(-1.0, 0.0).is_err());
        assert_eq!(
            RewarmEstimate::new(1.0, 2.0).unwrap_err(),
            "RewarmEstimate incremental cost 2.0 cannot exceed the cold cost 1.0"
        );
        let estimate = RewarmEstimate::new(1.0, 0.5).unwrap();
        let policy = debug_stand_in_policy();
        assert!(
            ColdCacheWarning::new(policy.clone(), estimate, 1, None, ColdCacheReason::Idle)
                .is_err()
        );
        assert!(
            ColdCacheWarning::new(
                policy.clone(),
                estimate,
                1,
                Some(1.0),
                ColdCacheReason::AgeUnknown
            )
            .is_err()
        );
        assert!(
            ColdCacheWarning::new(policy, estimate, 1, None, ColdCacheReason::AgeUnknown).is_ok()
        );
    }

    #[test]
    fn formats_ages_windows_and_costs() {
        assert_eq!(format_cache_age(-5.0), "0m");
        assert_eq!(format_cache_age(59.9), "0m");
        assert_eq!(format_cache_age(360.0), "6m");
        assert_eq!(format_cache_age(3600.0), "1h");
        assert_eq!(format_cache_age(3720.0), "1h 2m");
        assert_eq!(format_cache_window(300), "5m");
        assert_eq!(format_cache_window(1800), "30m");
        assert_eq!(format_cache_window(3600), "1h");
        assert_eq!(format_cache_window(86400), "24h");
        for (value, expected) in [
            (0.0, "$0.00"),
            (-1.0, "$0.00"),
            (0.004, "<$0.01"),
            (0.01, "~$0.01"),
            (0.062, "~$0.07"),
            (0.0999, "~$0.10"),
            (0.1, "~$0.10"),
            (0.345, "~$0.35"),
            (0.6234, "~$0.63"),
            (0.62, "~$0.62"),
            (1.0, "~$1.0"),
            (1.23, "~$1.3"),
            (9.99, "~$10"),
            (12.0, "~$12"),
            (12.01, "~$13"),
            (99.5, "~$100"),
            (1234.0, "~$1300"),
        ] {
            assert_eq!(format_cost_estimate(value), expected, "{value}");
        }
    }

    #[test]
    fn timestamps_parse_aware_values_only() {
        let parsed =
            parse_cache_timestamp(Some(&json!("2026-01-02T03:04:05.123456+02:00"))).unwrap();
        assert_eq!(iso_utc(parsed), "2026-01-02T01:04:05.123456+00:00");
        let whole = parse_cache_timestamp(Some(&json!("2026-01-02T03:04:05Z"))).unwrap();
        assert_eq!(iso_utc(whole), "2026-01-02T03:04:05+00:00");
        assert!(parse_cache_timestamp(Some(&json!("2026-01-02T03:04:05"))).is_none());
        assert!(parse_cache_timestamp(Some(&json!(""))).is_none());
        assert!(parse_cache_timestamp(Some(&json!(5))).is_none());
        let activity = parse_cache_activity(&json!({
            "requested_at": "2026-01-02T03:04:05+00:00",
            "model_spec": "anthropic:c",
            "endpoint": "default",
            "params": null,
        }))
        .unwrap();
        assert_eq!(activity.requested_at, "2026-01-02T03:04:05+00:00");
        assert_eq!(parse_cache_activity(&activity.to_value()), Some(activity.clone()));
        assert!(parse_cache_activity(&json!({"requested_at": "x"})).is_none());
        assert!(
            parse_cache_activity(&json!({
                "requested_at": "2026-01-02T03:04:05+00:00",
                "model_spec": "a:b", "endpoint": "default", "params": [1],
            }))
            .is_none()
        );
    }
}
