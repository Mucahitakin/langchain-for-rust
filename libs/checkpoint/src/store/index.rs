//! Configuration and helpers shared by store implementations.

use std::cmp::Ordering;
use std::sync::Arc;
use std::time::Duration;

use langchain_core::{Embeddings, Error, Result};
use serde_json::{Map, Value};

use super::{Indexing, Item, SearchItem, Ttl};
use crate::now_ms;

/// Returns the current time in milliseconds since 1970. Tests inject their
/// own to check expiry without sleeping.
pub type Clock = Arc<dyn Fn() -> u64 + Send + Sync>;

/// Which fields are embedded, and how.
#[derive(Clone)]
pub struct IndexConfig {
    /// Turns text into vectors.
    pub embeddings: Arc<dyn Embeddings>,
    /// Paths of the fields to embed: `"$"` for the whole value, `"a.b"` for a
    /// nested field, `"a[0]"` or `"a[*]"` for array elements. Each match is
    /// embedded separately; an item scores as its best match.
    pub fields: Vec<String>,
}

impl IndexConfig {
    /// Embeds whole values.
    pub fn new(embeddings: Arc<dyn Embeddings>) -> Self {
        Self { embeddings, fields: vec!["$".into()] }
    }

    /// Embeds these fields instead.
    #[must_use]
    pub fn with_fields(mut self, fields: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.fields = fields.into_iter().map(Into::into).collect();
        self
    }

    /// Embeds the parts of `value` that `indexing` selects; strings as they
    /// are, other values as JSON. Fails on a malformed path.
    pub async fn embed_value(&self, value: &Value, indexing: &Indexing) -> Result<Vec<Vec<f32>>> {
        let fields = match indexing {
            Indexing::Default => &self.fields,
            Indexing::Off => return Ok(Vec::new()),
            Indexing::Fields(fields) => fields,
        };
        let mut texts = Vec::new();
        for field in fields {
            let mut found = Vec::new();
            collect(value, &parse_path(field)?, &mut found);
            texts.extend(found.into_iter().filter(|v| !v.is_null()).map(|v| match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            }));
        }
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.embeddings.embed_documents(&texts).await
    }
}

/// Expiry settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TtlConfig {
    /// Time to live of items put with [`Ttl::Default`]; `None` keeps them.
    pub default_ttl: Option<Duration>,
    /// Whether `get` and searches renew the time to live of what they return.
    pub refresh_on_read: bool,
}

impl Default for TtlConfig {
    fn default() -> Self {
        Self { default_ttl: None, refresh_on_read: true }
    }
}

/// How a store indexes, expires and tells time.
#[derive(Clone)]
pub struct StoreConfig {
    /// Enables ranking by similarity.
    pub index: Option<IndexConfig>,
    /// Expiry.
    pub ttl: TtlConfig,
    /// Time source.
    pub clock: Clock,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self { index: None, ttl: TtlConfig::default(), clock: Arc::new(now_ms) }
    }
}

impl StoreConfig {
    /// Sets the index.
    #[must_use]
    pub fn with_index(mut self, index: IndexConfig) -> Self {
        self.index = Some(index);
        self
    }

    /// Sets expiry.
    #[must_use]
    pub fn with_ttl(mut self, ttl: TtlConfig) -> Self {
        self.ttl = ttl;
        self
    }

    /// Sets the time source.
    #[must_use]
    pub fn with_clock(mut self, clock: impl Fn() -> u64 + Send + Sync + 'static) -> Self {
        self.clock = Arc::new(clock);
        self
    }

    /// The current time.
    pub fn now(&self) -> u64 {
        (self.clock)()
    }

    /// Time to live in milliseconds, or `None` for forever.
    pub fn ttl_ms(&self, ttl: Ttl) -> Option<u64> {
        let duration = match ttl {
            Ttl::Default => self.ttl.default_ttl?,
            Ttl::Never => return None,
            Ttl::After(duration) => duration,
        };
        Some(u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
    }

    /// Embeds a value for storage; empty without an index.
    pub async fn embed_value(&self, value: &Value, indexing: &Indexing) -> Result<Vec<Vec<f32>>> {
        match &self.index {
            Some(index) => index.embed_value(value, indexing).await,
            None => Ok(Vec::new()),
        }
    }

    /// Embeds query text; `None` without text or without an index.
    pub async fn embed_query(&self, query: Option<&str>) -> Result<Option<Vec<f32>>> {
        match (&self.index, query) {
            (Some(index), Some(text)) => Ok(Some(index.embeddings.embed_query(text).await?)),
            _ => Ok(None),
        }
    }
}

/// Whether the value is an object whose top-level fields equal the filter's.
pub fn matches_filter(value: &Value, filter: &Map<String, Value>) -> bool {
    filter.iter().all(|(field, expected)| value.get(field) == Some(expected))
}

/// Cosine similarity, or zero when either vector has no length.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let denominator = norm(a) * norm(b);
    if denominator == 0.0 { 0.0 } else { dot / denominator }
}

/// Best similarity of any stored vector to the query, `None` if there are no
/// stored vectors.
pub fn best_score(vectors: &[Vec<f32>], query: &[f32]) -> Option<f32> {
    vectors.iter().map(|v| cosine_similarity(v, query)).max_by(f32::total_cmp)
}

/// Orders candidates for a search and takes one page. With `ranked`, scored
/// items come first, best first; ties and unscored items keep their order.
pub fn rank(
    mut candidates: Vec<(Item, Option<f32>)>,
    ranked: bool,
    offset: usize,
    limit: usize,
) -> Vec<SearchItem> {
    if ranked {
        candidates.sort_by(|(_, a), (_, b)| match (a, b) {
            (Some(a), Some(b)) => b.total_cmp(a),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        });
    }
    candidates
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|(item, score)| SearchItem { item, score })
        .collect()
}

enum Step<'a> {
    Key(&'a str),
    Index(usize),
    All,
}

fn parse_path(path: &str) -> Result<Vec<Step<'_>>> {
    let bad = || Error::InvalidInput(format!("bad index field path {path:?}"));
    if path == "$" {
        return Ok(Vec::new());
    }
    let mut steps = Vec::new();
    for part in path.split('.') {
        let name_end = part.find('[').unwrap_or(part.len());
        let (name, mut rest) = part.split_at(name_end);
        if !name.is_empty() {
            steps.push(Step::Key(name));
        } else if rest.is_empty() {
            return Err(bad());
        }
        while !rest.is_empty() {
            let (inner, after) =
                rest.strip_prefix('[').and_then(|r| r.split_once(']')).ok_or_else(bad)?;
            steps.push(if inner == "*" {
                Step::All
            } else {
                Step::Index(inner.parse().map_err(|_| bad())?)
            });
            rest = after;
        }
    }
    Ok(steps)
}

fn collect<'v>(value: &'v Value, steps: &[Step<'_>], found: &mut Vec<&'v Value>) {
    match steps.split_first() {
        None => found.push(value),
        Some((Step::Key(key), rest)) => {
            if let Some(v) = value.get(*key) {
                collect(v, rest, found);
            }
        }
        Some((Step::Index(index), rest)) => {
            if let Some(v) = value.get(*index) {
                collect(v, rest, found);
            }
        }
        Some((Step::All, rest)) => {
            if let Value::Array(values) = value {
                for v in values {
                    collect(v, rest, found);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    fn texts(value: &Value, path: &str) -> Vec<Value> {
        let mut found = Vec::new();
        collect(value, &parse_path(path).unwrap(), &mut found);
        found.into_iter().cloned().collect()
    }

    #[test]
    fn paths_select_fields() {
        let value = json!({"a": {"b": "x"}, "list": [{"t": 1}, {"t": 2}]});
        assert_eq!(texts(&value, "$"), std::slice::from_ref(&value));
        assert_eq!(texts(&value, "a.b"), [json!("x")]);
        assert_eq!(texts(&value, "list[*].t"), [json!(1), json!(2)]);
        assert_eq!(texts(&value, "list[1].t"), [json!(2)]);
        assert!(texts(&value, "missing").is_empty());
        for bad in ["", "a..b", "a[", "a[x]"] {
            assert!(parse_path(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn cosine_handles_zero_vectors() {
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
        assert!((cosine_similarity(&[1.0, 1.0], &[2.0, 2.0]) - 1.0).abs() < 1e-6);
    }
}
