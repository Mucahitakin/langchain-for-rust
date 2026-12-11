//! Python's `CostBreakdown` and its merging.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::estimate::{CostEstimate, cache_token_counts, token_count};

/// Python's `COST_BREAKDOWN_VERSION`.
pub const COST_BREAKDOWN_VERSION: u64 = 1;

/// The unpriced token keys and the all-usage key each is part of, Python's
/// `_UNPRICED_TOKEN_KEYS`.
const UNPRICED_TOKEN_KEYS: [(&str, &str); 5] = [
    ("unpriced_input_tokens", "input_tokens"),
    ("unpriced_output_tokens", "output_tokens"),
    ("unpriced_cache_creation_tokens", "cache_creation_tokens"),
    ("unpriced_cache_read_tokens", "cache_read_tokens"),
    ("unpriced_reasoning_tokens", "reasoning_tokens"),
];

const COUNT_KEYS: [&str; 7] = [
    "request_count",
    "priced_request_count",
    "input_tokens",
    "output_tokens",
    "cache_creation_tokens",
    "cache_read_tokens",
    "reasoning_tokens",
];

const COST_KEYS: [&str; 6] = [
    "input_cost_usd",
    "output_cost_usd",
    "total_cost_usd",
    "cache_creation_cost_usd",
    "cache_read_cost_usd",
    "reasoning_cost_usd",
];

const FLAG_KEYS: [&str; 11] = [
    "input_tokens_complete",
    "output_tokens_complete",
    "cache_creation_tokens_complete",
    "cache_read_tokens_complete",
    "reasoning_tokens_complete",
    "input_cost_complete",
    "output_cost_complete",
    "cache_creation_cost_complete",
    "cache_read_cost_complete",
    "reasoning_cost_complete",
    "historical_complete",
];

const CATEGORIES: [&str; 5] = ["input", "output", "cache_creation", "cache_read", "reasoning"];

/// Whether each cost category is complete over the priced requests,
/// Python's `priced_cost_complete`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[allow(missing_docs)]
pub struct PricedCostComplete {
    pub input: bool,
    pub output: bool,
    pub cache_creation: bool,
    pub cache_read: bool,
    pub reasoning: bool,
}

impl Default for PricedCostComplete {
    fn default() -> Self {
        Self { input: true, output: true, cache_creation: true, cache_read: true, reasoning: true }
    }
}

/// Python's `CostBreakdown`: the thread-wide structured estimate, stored in
/// the checkpoint and streamed with `session_cost` events. The `*_complete`
/// flags say whether every request reported (tokens) or priced (costs) that
/// part; `historical_complete` is false when older history could not be
/// broken down.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(missing_docs)]
pub struct CostBreakdown {
    pub version: u64,
    pub request_count: u64,
    pub priced_request_count: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_creation_tokens: u64,
    pub cache_read_tokens: u64,
    pub reasoning_tokens: u64,
    pub input_tokens_complete: bool,
    pub output_tokens_complete: bool,
    pub cache_creation_tokens_complete: bool,
    pub cache_read_tokens_complete: bool,
    pub reasoning_tokens_complete: bool,
    pub input_cost_usd: f64,
    pub output_cost_usd: f64,
    pub total_cost_usd: f64,
    pub cache_creation_cost_usd: f64,
    pub cache_read_cost_usd: f64,
    pub reasoning_cost_usd: f64,
    pub input_cost_complete: bool,
    pub output_cost_complete: bool,
    pub cache_creation_cost_complete: bool,
    pub cache_read_cost_complete: bool,
    pub reasoning_cost_complete: bool,
    pub historical_complete: bool,
    #[serde(default)]
    pub priced_cost_complete: PricedCostComplete,
    #[serde(default)]
    pub unpriced_input_tokens: u64,
    #[serde(default)]
    pub unpriced_output_tokens: u64,
    #[serde(default)]
    pub unpriced_cache_creation_tokens: u64,
    #[serde(default)]
    pub unpriced_cache_read_tokens: u64,
    #[serde(default)]
    pub unpriced_reasoning_tokens: u64,
    /// Whether the `unpriced_*` counts cover every unpriced request.
    #[serde(default)]
    pub unpriced_tokens_known: bool,
}

/// Python's `_empty_cost_breakdown`.
pub fn empty_cost_breakdown(historical_complete: bool) -> CostBreakdown {
    CostBreakdown {
        version: COST_BREAKDOWN_VERSION,
        request_count: 0,
        priced_request_count: 0,
        input_tokens: 0,
        output_tokens: 0,
        cache_creation_tokens: 0,
        cache_read_tokens: 0,
        reasoning_tokens: 0,
        input_tokens_complete: true,
        output_tokens_complete: true,
        cache_creation_tokens_complete: true,
        cache_read_tokens_complete: true,
        reasoning_tokens_complete: true,
        input_cost_usd: 0.0,
        output_cost_usd: 0.0,
        total_cost_usd: 0.0,
        cache_creation_cost_usd: 0.0,
        cache_read_cost_usd: 0.0,
        reasoning_cost_usd: 0.0,
        input_cost_complete: true,
        output_cost_complete: true,
        cache_creation_cost_complete: true,
        cache_read_cost_complete: true,
        reasoning_cost_complete: true,
        historical_complete,
        priced_cost_complete: PricedCostComplete::default(),
        unpriced_input_tokens: 0,
        unpriced_output_tokens: 0,
        unpriced_cache_creation_tokens: 0,
        unpriced_cache_read_tokens: 0,
        unpriced_reasoning_tokens: 0,
        unpriced_tokens_known: true,
    }
}

impl CostBreakdown {
    /// As the JSON mapping Python keeps.
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

fn to_map(breakdown: &CostBreakdown) -> Map<String, Value> {
    match breakdown.to_value() {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

fn from_map(map: Map<String, Value>) -> CostBreakdown {
    serde_json::from_value(Value::Object(map)).unwrap_or_else(|_| empty_cost_breakdown(false))
}

/// Python's `isinstance(value, int) and not isinstance(value, bool) and
/// value >= 0`.
fn non_negative_int(value: Option<&Value>) -> Option<u64> {
    value.and_then(Value::as_u64)
}

fn finite_non_negative(value: Option<&Value>) -> Option<f64> {
    value.filter(|v| v.is_number()).and_then(Value::as_f64).filter(|v| v.is_finite() && *v >= 0.0)
}

/// Python's truthiness of a JSON value.
pub(super) fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `_merge_cost_breakdowns`: the sum of two breakdowns, either of
/// which may be missing or come from an old checkpoint (any JSON value).
pub fn merge_cost_breakdowns(left: Option<&Value>, right: Option<&Value>) -> CostBreakdown {
    let mut result = to_map(&empty_cost_breakdown(true));
    for source in [left, right] {
        let Some(source) = source else { continue };
        let object = source
            .as_object()
            .filter(|o| o.get("version").and_then(Value::as_u64) == Some(COST_BREAKDOWN_VERSION))
            .filter(|o| o.get("version").is_some_and(Value::is_u64));
        let Some(source) = object else {
            if truthy(source) {
                result.insert("historical_complete".into(), false.into());
            }
            continue;
        };
        for key in COUNT_KEYS {
            match non_negative_int(source.get(key)) {
                Some(value) => {
                    let total = result.get(key).and_then(Value::as_u64).unwrap_or(0);
                    result.insert(key.into(), total.saturating_add(value).into());
                }
                None => {
                    result.insert("historical_complete".into(), false.into());
                }
            }
        }
        for key in COST_KEYS {
            match finite_non_negative(source.get(key)) {
                Some(value) => {
                    let total = result.get(key).and_then(Value::as_f64).unwrap_or(0.0);
                    result.insert(key.into(), (total + value).into());
                }
                None => {
                    result.insert("historical_complete".into(), false.into());
                }
            }
        }
        for key in FLAG_KEYS {
            let current = result.get(key) == Some(&Value::Bool(true));
            let incoming = source.get(key) == Some(&Value::Bool(true));
            result.insert(key.into(), (current && incoming).into());
        }
        merge_unpriced_tokens(&mut result, source);
        merge_priced_cost_completeness(&mut result, source);
    }
    from_map(result)
}

/// Python's `_merge_priced_cost_completeness`.
fn merge_priced_cost_completeness(result: &mut Map<String, Value>, source: &Map<String, Value>) {
    if source.get("priced_request_count").and_then(Value::as_f64) == Some(0.0) {
        return;
    }
    let flags = source.get("priced_cost_complete").and_then(Value::as_object);
    let mut merged =
        result.get("priced_cost_complete").and_then(Value::as_object).cloned().unwrap_or_default();
    for category in CATEGORIES {
        let complete = merged.get(category) == Some(&Value::Bool(true));
        let value = match flags {
            Some(flags) => flags.get(category),
            None => source.get(&format!("{category}_cost_complete")),
        };
        merged.insert(category.into(), (complete && value == Some(&Value::Bool(true))).into());
    }
    result.insert("priced_cost_complete".into(), Value::Object(merged));
}

/// Python's `_merge_unpriced_tokens`.
fn merge_unpriced_tokens(result: &mut Map<String, Value>, source: &Map<String, Value>) {
    let counts: Vec<u64> = UNPRICED_TOKEN_KEYS
        .iter()
        .filter_map(|(key, _)| non_negative_int(source.get(*key)))
        .collect();
    if source.get("unpriced_tokens_known") == Some(&Value::Bool(true))
        && counts.len() == UNPRICED_TOKEN_KEYS.len()
    {
        for ((key, _), count) in UNPRICED_TOKEN_KEYS.iter().zip(counts) {
            let total = result.get(*key).and_then(Value::as_u64).unwrap_or(0);
            result.insert((*key).into(), total.saturating_add(count).into());
        }
        return;
    }
    if source.get("request_count") != source.get("priced_request_count") {
        result.insert("unpriced_tokens_known".into(), false.into());
    }
}

/// Python's `_breakdown_for_estimate`: one request's breakdown; an unpriced
/// request keeps its reported tokens.
pub fn breakdown_for_estimate(
    estimate: Option<&CostEstimate>,
    usage_metadata: Option<&Value>,
    provider: &str,
    historical_complete: bool,
) -> CostBreakdown {
    let mut result = empty_cost_breakdown(historical_complete);
    result.request_count = 1;
    let Some(estimate) = estimate else {
        retain_unpriced_tokens(&mut result, usage_metadata, provider);
        result.unpriced_input_tokens = result.input_tokens;
        result.unpriced_output_tokens = result.output_tokens;
        result.unpriced_cache_creation_tokens = result.cache_creation_tokens;
        result.unpriced_cache_read_tokens = result.cache_read_tokens;
        result.unpriced_reasoning_tokens = result.reasoning_tokens;
        result.input_cost_complete = false;
        result.output_cost_complete = false;
        result.cache_creation_cost_complete = false;
        result.cache_read_cost_complete = false;
        result.reasoning_cost_complete = false;
        return result;
    };
    result.priced_request_count = 1;
    result.input_tokens = estimate.input_tokens;
    result.output_tokens = estimate.output_tokens;
    result.input_cost_usd = estimate.input_cost_usd;
    result.output_cost_usd = estimate.output_cost_usd;
    result.total_cost_usd = estimate.total_cost_usd;
    result.cache_creation_tokens_complete = estimate.cache_creation_tokens.is_some();
    result.cache_read_tokens_complete = estimate.cache_read_tokens.is_some();
    result.reasoning_tokens_complete = estimate.reasoning_tokens.is_some();
    result.cache_creation_cost_complete = estimate.cache_creation_cost_usd.is_some();
    result.cache_read_cost_complete = estimate.cache_read_cost_usd.is_some();
    result.reasoning_cost_complete = estimate.reasoning_cost_usd.is_some();
    if let Some(tokens) = estimate.cache_creation_tokens {
        result.cache_creation_tokens = tokens;
    }
    if let Some(tokens) = estimate.cache_read_tokens {
        result.cache_read_tokens = tokens;
    }
    if let Some(tokens) = estimate.reasoning_tokens {
        result.reasoning_tokens = tokens;
    }
    if let Some(cost) = estimate.cache_creation_cost_usd {
        result.cache_creation_cost_usd = cost;
    }
    if let Some(cost) = estimate.cache_read_cost_usd {
        result.cache_read_cost_usd = cost;
    }
    if let Some(cost) = estimate.reasoning_cost_usd {
        result.reasoning_cost_usd = cost;
    }
    result.priced_cost_complete = PricedCostComplete {
        input: result.input_cost_complete,
        output: result.output_cost_complete,
        cache_creation: result.cache_creation_cost_complete,
        cache_read: result.cache_read_cost_complete,
        reasoning: result.reasoning_cost_complete,
    };
    result
}

/// Python's `_retain_unpriced_tokens`.
fn retain_unpriced_tokens(result: &mut CostBreakdown, usage: Option<&Value>, provider: &str) {
    let empty = Value::Object(Map::new());
    let usage = usage.unwrap_or(&empty);
    let input = usage.get("input_tokens");
    result.input_tokens = token_count(input);
    result.input_tokens_complete = non_negative_int(input).is_some();
    let output = usage.get("output_tokens");
    result.output_tokens = token_count(output);
    result.output_tokens_complete = non_negative_int(output).is_some();
    let cache_reported = usage.get("input_token_details").is_some_and(Value::is_object);
    let (cache_read, writes) = cache_token_counts(Some(usage));
    result.cache_read_tokens = cache_read;
    result.cache_creation_tokens = writes.0 + writes.1 + writes.2;
    result.cache_read_tokens_complete = cache_reported;
    result.cache_creation_tokens_complete = cache_reported;
    let details = usage.get("output_token_details").and_then(Value::as_object);
    result.reasoning_tokens_complete = details.is_some();
    if let Some(details) = details {
        let reasoning = token_count(details.get("reasoning"));
        if provider.trim().to_lowercase() == "perplexity" {
            result.output_tokens += reasoning;
        }
        result.reasoning_tokens = reasoning.min(result.output_tokens);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use serde_json::json;

    #[test]
    fn merging_sums_and_flags_like_python() {
        let one = breakdown_for_estimate(
            None,
            Some(&json!({"input_tokens": 10, "output_tokens": 5})),
            "openai",
            true,
        );
        let merged = merge_cost_breakdowns(Some(&one.to_value()), Some(&one.to_value()));
        assert_eq!(merged.request_count, 2);
        assert_eq!(merged.unpriced_input_tokens, 20);
        assert!(merged.unpriced_tokens_known);
        assert!(!merged.input_cost_complete);
        assert!(!merged.cache_read_tokens_complete);
        assert!(merged.historical_complete);
        let legacy = merge_cost_breakdowns(Some(&json!({"version": 0})), None);
        assert!(!legacy.historical_complete);
        let empty = merge_cost_breakdowns(Some(&json!({})), None);
        assert!(empty.historical_complete);
    }
}
