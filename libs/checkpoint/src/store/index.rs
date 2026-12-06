//! Configuration and helpers shared by store implementations.

use std::cmp::Ordering;
use std::sync::Arc;
use std::time::Duration;

use langchain_core::{Embeddings, Error, Result};
use serde_json::Value;

pub use super::filter::{FILTER_OPERATORS, check_filter, matches_filter};
pub use super::path::{get_text_at_path, tokenize_path};
use super::{
    Indexing, Item, ListNamespacesOp, MatchCondition, NamespaceMatchType, SearchItem, Ttl,
};
use crate::now_ms;

/// Returns the current time in milliseconds since 1970. Tests inject their
/// own to check expiry without sleeping.
pub type Clock = Arc<dyn Fn() -> u64 + Send + Sync>;

/// Which fields are embedded, and how. Python `IndexConfig`.
#[derive(Clone)]
pub struct IndexConfig {
    /// Turns text into vectors. Python `embed`.
    pub embeddings: Arc<dyn Embeddings>,
    /// Paths of the fields to embed (Python `fields`, default `["$"]`):
    /// `"$"` for the whole value, `"a.b"` for a nested field, `"a[0]"`,
    /// `"a[-1]"` or `"a[*]"` for array elements, `"a.*"` for every field of
    /// an object, `"{a,b}"` for several fields. Each text found is embedded
    /// separately; an item scores as its best match. An empty list means
    /// `["$"]`. See [`get_text_at_path`].
    pub fields: Vec<String>,
    /// Length of every vector (Python `dims`). When set, vectors of another
    /// length are refused; `None` accepts any length.
    pub dims: Option<usize>,
}

impl IndexConfig {
    /// Embeds whole values.
    pub fn new(embeddings: Arc<dyn Embeddings>) -> Self {
        Self { embeddings, fields: vec!["$".into()], dims: None }
    }

    /// Embeds these fields instead.
    #[must_use]
    pub fn with_fields(mut self, fields: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.fields = fields.into_iter().map(Into::into).collect();
        self
    }

    /// Requires vectors of this length. Python `dims`.
    #[must_use]
    pub fn with_dims(mut self, dims: usize) -> Self {
        self.dims = Some(dims);
        self
    }

    /// The texts of `value` that `indexing` selects, in field order.
    pub fn texts(&self, value: &Value, indexing: &Indexing) -> Vec<String> {
        let whole = ["$".to_owned()];
        let fields: &[String] = match indexing {
            Indexing::Default if self.fields.is_empty() => &whole,
            Indexing::Default => &self.fields,
            Indexing::Off => return Vec::new(),
            Indexing::Fields(fields) => fields,
        };
        fields.iter().flat_map(|field| get_text_at_path(value, field)).collect()
    }

    /// Embeds the parts of `value` that `indexing` selects.
    pub async fn embed_value(&self, value: &Value, indexing: &Indexing) -> Result<Vec<Vec<f32>>> {
        let texts = self.texts(value, indexing);
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let vectors = self.embeddings.embed_documents(&texts).await?;
        if vectors.len() != texts.len() {
            return Err(Error::Parse(format!(
                "number of embeddings ({}) does not match number of texts ({})",
                vectors.len(),
                texts.len()
            )));
        }
        vectors.iter().try_for_each(|v| self.check_dims(v))?;
        Ok(vectors)
    }

    fn check_dims(&self, vector: &[f32]) -> Result<()> {
        match self.dims {
            Some(dims) if dims != vector.len() => Err(Error::InvalidInput(format!(
                "expected embeddings with {dims} dimensions, got {}",
                vector.len()
            ))),
            _ => Ok(()),
        }
    }
}

/// Expiry settings. Python `TTLConfig`; times are [`Duration`]s rather than
/// minutes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TtlConfig {
    /// Time to live of items put with [`Ttl::Default`]; `None` keeps them.
    /// Python `default_ttl`.
    pub default_ttl: Option<Duration>,
    /// Whether `get` and searches renew the time to live of what they return
    /// unless the call says otherwise. Python `refresh_on_read`, default
    /// `true`.
    pub refresh_on_read: bool,
    /// Whether reads and namespace listings leave out items that have expired
    /// but were not swept yet. Python `omit_expired`, default `false`: until
    /// a sweep deletes them, expired items are still returned (and a
    /// refreshing read renews them).
    pub omit_expired: bool,
    /// How often a [`TtlSweeper`](super::TtlSweeper) started without an
    /// explicit interval deletes expired items; `None` means five minutes.
    /// Python `sweep_interval_minutes`.
    pub sweep_interval: Option<Duration>,
}

impl Default for TtlConfig {
    fn default() -> Self {
        Self { default_ttl: None, refresh_on_read: true, omit_expired: false, sweep_interval: None }
    }
}

impl TtlConfig {
    /// Sets the default time to live.
    #[must_use]
    pub fn with_default_ttl(mut self, ttl: Duration) -> Self {
        self.default_ttl = Some(ttl);
        self
    }

    /// Sets whether reads renew the time to live.
    #[must_use]
    pub fn with_refresh_on_read(mut self, refresh: bool) -> Self {
        self.refresh_on_read = refresh;
        self
    }

    /// Sets whether expired, unswept items are hidden from reads.
    #[must_use]
    pub fn with_omit_expired(mut self, omit: bool) -> Self {
        self.omit_expired = omit;
        self
    }

    /// Sets the sweep interval.
    #[must_use]
    pub fn with_sweep_interval(mut self, interval: Duration) -> Self {
        self.sweep_interval = Some(interval);
        self
    }
}

/// How a store indexes, expires and tells time.
#[derive(Clone)]
pub struct StoreConfig {
    /// Enables ranking by similarity. Python `index`.
    pub index: Option<IndexConfig>,
    /// Expiry. Python `ttl`.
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

    /// Whether reads renew the time to live: `refresh` if given, else the
    /// configured default. Python `_ensure_refresh`.
    pub fn refresh(&self, refresh: Option<bool>) -> bool {
        refresh.unwrap_or(self.ttl.refresh_on_read)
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
            (Some(index), Some(text)) => {
                let vector = index.embeddings.embed_query(text).await?;
                index.check_dims(&vector)?;
                Ok(Some(vector))
            }
            _ => Ok(None),
        }
    }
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

/// Order of unranked results, as Python's PostgreSQL and SQLite stores:
/// most recently updated first, then by namespace and key.
pub fn recent_first(a: &Item, b: &Item) -> Ordering {
    b.updated_at_ms
        .cmp(&a.updated_at_ms)
        .then_with(|| a.namespace.cmp(&b.namespace))
        .then_with(|| a.key.cmp(&b.key))
}

/// Orders candidates for a search and takes one page. Candidates are first
/// put in [`recent_first`] order; with `ranked`, scored items then come
/// first, best first, and unscored items last.
pub fn rank(
    mut candidates: Vec<(Item, Option<f32>)>,
    ranked: bool,
    offset: usize,
    limit: usize,
) -> Vec<SearchItem> {
    candidates.sort_by(|(a, _), (b, _)| recent_first(a, b));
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

/// Whether a namespace satisfies a condition; `"*"` matches any one label.
/// Python `_does_match`.
pub fn does_match(condition: &MatchCondition, namespace: &[String]) -> bool {
    let path = &condition.path;
    if namespace.len() < path.len() {
        return false;
    }
    let label_matches = |(label, pattern): (&String, &String)| pattern == "*" || label == pattern;
    match condition.match_type {
        NamespaceMatchType::Prefix => namespace.iter().zip(path).all(label_matches),
        NamespaceMatchType::Suffix => {
            namespace.iter().rev().zip(path.iter().rev()).all(label_matches)
        }
    }
}

/// Answers a [`ListNamespacesOp`] from the namespaces that hold items:
/// keeps those matching every condition, truncates them to `max_depth`,
/// removes duplicates, sorts them and takes one page.
pub fn list_namespaces_in(
    namespaces: impl IntoIterator<Item = Vec<String>>,
    op: &ListNamespacesOp,
) -> Vec<Vec<String>> {
    let mut found: Vec<Vec<String>> = namespaces
        .into_iter()
        .filter(|ns| op.match_conditions.iter().all(|c| does_match(c, ns)))
        .map(|mut ns| {
            if let Some(depth) = op.max_depth {
                ns.truncate(depth);
            }
            ns
        })
        .collect();
    found.sort();
    found.dedup();
    found.into_iter().skip(op.offset).take(op.limit).collect()
}

/// The labels before the first wildcard of the first prefix condition: every
/// listed namespace lies under them.
pub fn literal_prefix(op: &ListNamespacesOp) -> Vec<String> {
    op.match_conditions
        .iter()
        .find(|c| c.match_type == NamespaceMatchType::Prefix)
        .map(|c| c.path.iter().take_while(|label| *label != "*").cloned().collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn cosine_handles_zero_vectors() {
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
        assert!((cosine_similarity(&[1.0, 1.0], &[2.0, 2.0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn conditions_match_like_python() {
        let ns = |p: &[&str]| p.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        let prefix = |p: &[&str]| MatchCondition::prefix(ns(p));
        let suffix = |p: &[&str]| MatchCondition::suffix(ns(p));
        assert!(does_match(&prefix(&["a", "*"]), &ns(&["a", "b", "c"])));
        assert!(!does_match(&prefix(&["a", "*"]), &ns(&["a"])));
        assert!(does_match(&suffix(&["*", "c"]), &ns(&["a", "b", "c"])));
        assert!(!does_match(&suffix(&["b"]), &ns(&["a", "b", "c"])));
        assert!(does_match(&prefix(&[]), &ns(&[])));
        let op = ListNamespacesOp::new().prefix(["a", "*", "x"]);
        assert_eq!(literal_prefix(&op), ["a"]);
    }
}
