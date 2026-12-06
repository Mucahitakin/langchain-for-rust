//! Interface. Mirrors Python's `langgraph.store.base`.

use std::collections::HashMap;
use std::ops::Deref;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use langchain_core::{Error, Result};
use serde_json::{Map, Value, json};

use super::index::{TtlConfig, check_filter, list_namespaces_in, literal_prefix, matches_filter};

/// A stored value. Python `Item`.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    /// Path of the collection, for example `["users", "42"]`.
    pub namespace: Vec<String>,
    /// Name within the collection.
    pub key: String,
    /// The value; stores built here only accept JSON objects, as Python's
    /// `dict[str, Any]`.
    pub value: Value,
    /// First write, in milliseconds since 1970. Python `created_at`.
    pub created_at_ms: u64,
    /// Last write, in milliseconds since 1970. Python `updated_at`.
    pub updated_at_ms: u64,
}

fn system_time(ms: u64) -> SystemTime {
    UNIX_EPOCH + Duration::from_millis(ms)
}

/// `datetime.isoformat()` of a UTC time, as Python prints it:
/// `2024-05-01T12:30:00.250000+00:00` (microseconds only when not zero).
fn iso_utc(ms: u64) -> String {
    let days = i64::try_from(ms / 86_400_000).unwrap_or(i64::MAX);
    let rest = ms % 86_400_000;
    let (h, m, s, milli) = (rest / 3_600_000, rest / 60_000 % 60, rest / 1000 % 60, rest % 1000);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let fraction = if milli == 0 { String::new() } else { format!(".{:06}", milli * 1000) };
    format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}{fraction}+00:00")
}

impl Item {
    /// First write. Python `created_at`.
    pub fn created_at(&self) -> SystemTime {
        system_time(self.created_at_ms)
    }

    /// Last write. Python `updated_at`.
    pub fn updated_at(&self) -> SystemTime {
        system_time(self.updated_at_ms)
    }

    /// The item as Python's `Item.dict()`: namespace, key, value and ISO 8601
    /// times.
    pub fn to_dict(&self) -> Value {
        json!({
            "namespace": self.namespace,
            "key": self.key,
            "value": self.value,
            "created_at": iso_utc(self.created_at_ms),
            "updated_at": iso_utc(self.updated_at_ms),
        })
    }
}

/// An item found by a search. Python `SearchItem`; it dereferences to its
/// [`Item`] as the Python class extends it.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchItem {
    /// The item.
    pub item: Item,
    /// Similarity to the query text (cosine similarity for the in-memory and
    /// SQLite stores); `None` when no query was given, the store has no
    /// index, or the item was not embedded.
    pub score: Option<f32>,
}

impl SearchItem {
    /// The item as Python's `SearchItem.dict()`: [`Item::to_dict`] plus
    /// `score`.
    pub fn to_dict(&self) -> Value {
        let mut dict = self.item.to_dict();
        if let Some(map) = dict.as_object_mut() {
            map.insert("score".into(), self.score.map_or(Value::Null, |s| json!(f64::from(s))));
        }
        dict
    }
}

impl Deref for SearchItem {
    type Target = Item;

    fn deref(&self) -> &Item {
        &self.item
    }
}

/// What [`Store::search_with`] looks for. Python `SearchOp` (also the
/// keyword arguments of `BaseStore.search`).
#[derive(Debug, Clone, PartialEq)]
pub struct SearchQuery {
    /// Namespace to search, including the namespaces below it. Python
    /// `namespace_prefix`.
    pub prefix: Vec<String>,
    /// Text to rank by similarity; needs a store built with an index.
    pub query: Option<String>,
    /// Conditions on top-level fields of the value: equality, nested partial
    /// matches and the operators `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`.
    /// See [`matches_filter`](super::index::matches_filter).
    pub filter: Option<Map<String, Value>>,
    /// Most items to return (default 10).
    pub limit: usize,
    /// Items to skip first.
    pub offset: usize,
    /// Whether returned items get their time to live renewed; `None` uses
    /// the store's `refresh_on_read`.
    pub refresh_ttl: Option<bool>,
}

/// Python's name for [`SearchQuery`].
pub type SearchOp = SearchQuery;

impl SearchQuery {
    /// Searches `prefix` for the first ten items.
    pub fn new(prefix: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            prefix: prefix.into_iter().map(Into::into).collect(),
            query: None,
            filter: None,
            limit: 10,
            offset: 0,
            refresh_ttl: None,
        }
    }

    /// Ranks by similarity to `text`.
    #[must_use]
    pub fn query(mut self, text: impl Into<String>) -> Self {
        self.query = Some(text.into());
        self
    }

    /// Keeps only values passing this filter.
    #[must_use]
    pub fn filter(mut self, filter: Map<String, Value>) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Sets the most items to return.
    #[must_use]
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Sets the items to skip.
    #[must_use]
    pub fn offset(mut self, offset: usize) -> Self {
        self.offset = offset;
        self
    }

    /// Overrides whether returned items get their time to live renewed.
    #[must_use]
    pub fn refresh_ttl(mut self, refresh: bool) -> Self {
        self.refresh_ttl = Some(refresh);
        self
    }
}

impl Default for SearchQuery {
    fn default() -> Self {
        Self::new(Vec::<String>::new())
    }
}

/// Which parts of a value are embedded for search. Python `PutOp.index`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Indexing {
    /// The fields of the store's index configuration. Python `None`.
    #[default]
    Default,
    /// Nothing; the item is found by namespace and filter only. Python
    /// `False`.
    Off,
    /// These field paths instead of the configured ones. Python `list[str]`.
    Fields(Vec<String>),
}

/// How long an item lives. Python `PutOp.ttl` / the `ttl` argument of `put`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Ttl {
    /// The store's default time to live, if it has one. Python
    /// `NOT_PROVIDED`.
    #[default]
    Default,
    /// Forever. Python `None`.
    Never,
    /// This long after the write, or after the last read when reads refresh.
    /// Python a number of minutes.
    After(Duration),
}

/// Options for [`Store::put_with`]: the `index` and `ttl` arguments of
/// Python's `put`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PutOptions {
    /// What to embed.
    pub index: Indexing,
    /// How long the item lives.
    pub ttl: Ttl,
}

/// Reads one item. Python `GetOp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GetOp {
    /// Namespace of the item.
    pub namespace: Vec<String>,
    /// Key of the item.
    pub key: String,
    /// Whether to renew the item's time to live; `None` uses the store's
    /// `refresh_on_read`. (Python resolves this before building the op.)
    pub refresh_ttl: Option<bool>,
}

impl GetOp {
    /// Reads `key` in `namespace`.
    pub fn new(
        namespace: impl IntoIterator<Item = impl Into<String>>,
        key: impl Into<String>,
    ) -> Self {
        Self {
            namespace: namespace.into_iter().map(Into::into).collect(),
            key: key.into(),
            refresh_ttl: None,
        }
    }
}

/// Writes or deletes one item. Python `PutOp`.
#[derive(Debug, Clone, PartialEq)]
pub struct PutOp {
    /// Namespace of the item.
    pub namespace: Vec<String>,
    /// Key of the item.
    pub key: String,
    /// The new value, or `None` to delete the item.
    pub value: Option<Value>,
    /// What to embed.
    pub index: Indexing,
    /// How long the item lives.
    pub ttl: Ttl,
}

impl PutOp {
    /// Writes `value`.
    pub fn put(
        namespace: impl IntoIterator<Item = impl Into<String>>,
        key: impl Into<String>,
        value: Value,
    ) -> Self {
        Self {
            namespace: namespace.into_iter().map(Into::into).collect(),
            key: key.into(),
            value: Some(value),
            index: Indexing::Default,
            ttl: Ttl::Default,
        }
    }

    /// Deletes the item.
    pub fn delete(
        namespace: impl IntoIterator<Item = impl Into<String>>,
        key: impl Into<String>,
    ) -> Self {
        Self { value: None, ..Self::put(namespace, key, Value::Null) }
    }
}

/// Which end of a namespace a [`MatchCondition`] looks at. Python
/// `NamespaceMatchType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NamespaceMatchType {
    /// Match from the start. Python `"prefix"`.
    Prefix,
    /// Match from the end. Python `"suffix"`.
    Suffix,
}

/// A pattern for namespaces; the label `"*"` matches any one label. Python
/// `MatchCondition`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchCondition {
    /// Where to match.
    pub match_type: NamespaceMatchType,
    /// The labels to match, possibly `"*"`. Python `path` (a `NamespacePath`).
    pub path: Vec<String>,
}

impl MatchCondition {
    /// Namespaces starting with `path`.
    pub fn prefix(path: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            match_type: NamespaceMatchType::Prefix,
            path: path.into_iter().map(Into::into).collect(),
        }
    }

    /// Namespaces ending with `path`.
    pub fn suffix(path: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            match_type: NamespaceMatchType::Suffix,
            path: path.into_iter().map(Into::into).collect(),
        }
    }
}

/// Lists namespaces that hold items. Python `ListNamespacesOp` (also the
/// keyword arguments of `BaseStore.list_namespaces`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListNamespacesOp {
    /// Conditions every listed namespace meets.
    pub match_conditions: Vec<MatchCondition>,
    /// Namespaces are cut to this many labels, then duplicates removed.
    pub max_depth: Option<usize>,
    /// Most namespaces to return (default 100).
    pub limit: usize,
    /// Namespaces to skip first.
    pub offset: usize,
}

impl Default for ListNamespacesOp {
    fn default() -> Self {
        Self { match_conditions: Vec::new(), max_depth: None, limit: 100, offset: 0 }
    }
}

impl ListNamespacesOp {
    /// Lists the first hundred namespaces.
    pub fn new() -> Self {
        Self::default()
    }

    /// Keeps namespaces starting with `path` (`"*"` matches any label); an
    /// empty path adds no condition, as in Python.
    #[must_use]
    pub fn prefix(mut self, path: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let condition = MatchCondition::prefix(path);
        if !condition.path.is_empty() {
            self.match_conditions.push(condition);
        }
        self
    }

    /// Keeps namespaces ending with `path`; an empty path adds no condition.
    #[must_use]
    pub fn suffix(mut self, path: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let condition = MatchCondition::suffix(path);
        if !condition.path.is_empty() {
            self.match_conditions.push(condition);
        }
        self
    }

    /// Cuts namespaces to `depth` labels.
    #[must_use]
    pub fn max_depth(mut self, depth: usize) -> Self {
        self.max_depth = Some(depth);
        self
    }

    /// Sets the most namespaces to return.
    #[must_use]
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Sets the namespaces to skip.
    #[must_use]
    pub fn offset(mut self, offset: usize) -> Self {
        self.offset = offset;
        self
    }
}

/// One operation of [`Store::batch`]. Python `Op`.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// Read an item.
    Get(GetOp),
    /// Search.
    Search(SearchOp),
    /// Write or delete an item.
    Put(PutOp),
    /// List namespaces.
    ListNamespaces(ListNamespacesOp),
}

/// The result of one [`Op`]. Python `Result`.
#[derive(Debug, Clone, PartialEq)]
pub enum OpResult {
    /// Of [`Op::Get`].
    Item(Option<Item>),
    /// Of [`Op::Search`].
    Items(Vec<SearchItem>),
    /// Of [`Op::ListNamespaces`].
    Namespaces(Vec<Vec<String>>),
    /// Of [`Op::Put`]. Python `None`.
    Done,
}

/// Checks the labels of a namespace used for reading: each must be
/// non-empty and hold neither `.` nor NUL. Python
/// `_validate_namespace_labels`; failures are [`Error::InvalidInput`]
/// (Python `InvalidNamespaceError`).
pub fn validate_namespace_labels(namespace: &[String]) -> Result<()> {
    for label in namespace {
        let problem = if label.contains('.') {
            "cannot contain periods ('.')"
        } else if label.contains('\0') {
            "cannot contain NUL bytes"
        } else if label.is_empty() {
            "cannot be empty strings"
        } else {
            continue;
        };
        return Err(Error::InvalidInput(format!(
            "invalid namespace label {label:?} in {namespace:?}: namespace labels {problem}"
        )));
    }
    Ok(())
}

/// Checks a namespace written to: as [`validate_namespace_labels`], and it
/// must not be empty nor start with `"langgraph"`. Python
/// `_validate_namespace`.
pub fn validate_namespace(namespace: &[String]) -> Result<()> {
    if namespace.is_empty() {
        return Err(Error::InvalidInput("namespace cannot be empty".into()));
    }
    validate_namespace_labels(namespace)?;
    if namespace[0] == "langgraph" {
        return Err(Error::InvalidInput(format!(
            "root label for namespace cannot be \"langgraph\"; got {namespace:?}"
        )));
    }
    Ok(())
}

/// Checks the namespaces of an op. Python `validate_op_namespace`.
pub fn validate_op_namespace(op: &Op) -> Result<()> {
    match op {
        Op::Get(GetOp { namespace, .. }) | Op::Put(PutOp { namespace, .. }) => {
            validate_namespace_labels(namespace)
        }
        Op::Search(search) => validate_namespace_labels(&search.prefix),
        Op::ListNamespaces(list) => {
            list.match_conditions.iter().try_for_each(|c| validate_namespace_labels(&c.path))
        }
    }
}

/// Checks a value to be stored: Python stores only accept mappings.
pub fn validate_value(value: &Value) -> Result<()> {
    if value.is_object() {
        Ok(())
    } else {
        Err(Error::InvalidInput("store values must be JSON objects".into()))
    }
}

/// The checks Python's `BaseStore.put` makes before writing: the namespace,
/// and that a time to live is only asked of a store that supports it.
pub fn validate_put(
    store: &(impl Store + ?Sized),
    namespace: &[String],
    value: &Value,
    ttl: Ttl,
) -> Result<()> {
    validate_namespace(namespace)?;
    validate_value(value)?;
    if matches!(ttl, Ttl::After(_)) && !store.supports_ttl() {
        return Err(Error::InvalidInput(
            "TTL is not supported by this store; use a store that supports it or Ttl::Never".into(),
        ));
    }
    Ok(())
}

/// Checks a search: its prefix and the operators of its filter.
pub fn validate_search(query: &SearchQuery) -> Result<()> {
    validate_namespace_labels(&query.prefix)?;
    query.filter.as_ref().map_or(Ok(()), check_filter)
}

/// A namespaced key-value store. Python `BaseStore`.
///
/// Put the user or tenant in the namespace and take it from trusted context,
/// never from text the model wrote.
///
/// Only `put`, `get`, `delete` and `search` must be written; the rest have
/// defaults built on them. The stores of this workspace implement all of it
/// with Python's semantics.
#[async_trait]
pub trait Store: Send + Sync {
    /// Creates or replaces a value with the default options. Python `put` /
    /// `aput` without `index` and `ttl`.
    async fn put(&self, namespace: &[String], key: &str, value: Value) -> Result<()>;

    /// Returns a value, renewing its time to live if the store's
    /// `refresh_on_read` says so. Python `get` / `aget`.
    async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>>;

    /// Deletes a value; a missing one is ignored. Python `delete` / `adelete`.
    async fn delete(&self, namespace: &[String], key: &str) -> Result<()>;

    /// Returns items in `prefix` and the namespaces below it, most recently
    /// updated first (then by namespace and key). Python `search` without
    /// `query` or `filter`.
    async fn search(&self, prefix: &[String], limit: usize, offset: usize) -> Result<Vec<Item>>;

    /// Creates or replaces a value with indexing and expiry options. Python
    /// `put(namespace, key, value, index, ttl=...)`.
    ///
    /// The default refuses a time to live unless [`Store::supports_ttl`] and
    /// otherwise ignores the options.
    async fn put_with(
        &self,
        namespace: &[String],
        key: &str,
        value: Value,
        options: PutOptions,
    ) -> Result<()> {
        if matches!(options.ttl, Ttl::After(_)) && !self.supports_ttl() {
            validate_put(self, namespace, &value, options.ttl)?;
        }
        self.put(namespace, key, value).await
    }

    /// Returns a value, renewing its time to live if `refresh_ttl` says so
    /// (`None`: the store's `refresh_on_read`). Python
    /// `get(namespace, key, refresh_ttl=...)`.
    ///
    /// The default ignores `refresh_ttl`.
    async fn get_with(
        &self,
        namespace: &[String],
        key: &str,
        refresh_ttl: Option<bool>,
    ) -> Result<Option<Item>> {
        let _ = refresh_ttl;
        self.get(namespace, key).await
    }

    /// Searches with a filter and, if the store has an index, ranks by
    /// similarity to the query text: best first, unembedded items last.
    /// Without query text the order is that of [`Store::search`]. Python
    /// `search(namespace_prefix, query=..., filter=..., limit=..., offset=...,
    /// refresh_ttl=...)`.
    ///
    /// The default pages through [`Store::search`] and applies the filter,
    /// ignoring the query text.
    async fn search_with(&self, query: &SearchQuery) -> Result<Vec<SearchItem>> {
        validate_search(query)?;
        let wanted = query.offset.saturating_add(query.limit);
        let found = scan(
            self,
            &query.prefix,
            |item| query.filter.as_ref().is_none_or(|f| matches_filter(&item.value, f)),
            wanted,
        )
        .await?;
        Ok(found
            .into_iter()
            .skip(query.offset)
            .take(query.limit)
            .map(|item| SearchItem { item, score: None })
            .collect())
    }

    /// Lists namespaces holding items, sorted. Python `list_namespaces(
    /// prefix=..., suffix=..., max_depth=..., limit=..., offset=...)`.
    ///
    /// The default pages through [`Store::search`] over everything under the
    /// literal part of the prefix.
    async fn list_namespaces(&self, op: &ListNamespacesOp) -> Result<Vec<Vec<String>>> {
        op.match_conditions.iter().try_for_each(|c| validate_namespace_labels(&c.path))?;
        let items = scan(self, &literal_prefix(op), |_| true, usize::MAX).await?;
        let mut namespaces: Vec<Vec<String>> = items.into_iter().map(|i| i.namespace).collect();
        namespaces.sort();
        namespaces.dedup();
        Ok(list_namespaces_in(namespaces, op))
    }

    /// Runs several operations. Python `batch` / `abatch`.
    ///
    /// As in Python, every read sees the store as it was before the batch:
    /// reads run first, in order, then the writes, of which only the last
    /// one per item counts. Results are in the order of `ops`. Operations
    /// are not atomic as a group.
    async fn batch(&self, ops: Vec<Op>) -> Result<Vec<OpResult>> {
        ops.iter().try_for_each(validate_op_namespace)?;
        let mut results = Vec::with_capacity(ops.len());
        let mut puts: Vec<PutOp> = Vec::new();
        let mut put_index: HashMap<(Vec<String>, String), usize> = HashMap::new();
        for op in ops {
            results.push(match op {
                Op::Get(get) => {
                    OpResult::Item(self.get_with(&get.namespace, &get.key, get.refresh_ttl).await?)
                }
                Op::Search(search) => OpResult::Items(self.search_with(&search).await?),
                Op::ListNamespaces(list) => {
                    OpResult::Namespaces(self.list_namespaces(&list).await?)
                }
                Op::Put(put) => {
                    let id = (put.namespace.clone(), put.key.clone());
                    match put_index.get(&id) {
                        Some(&at) => puts[at] = put,
                        None => {
                            put_index.insert(id, puts.len());
                            puts.push(put);
                        }
                    }
                    OpResult::Done
                }
            });
        }
        for put in puts {
            match put.value {
                Some(value) => {
                    let options = PutOptions { index: put.index, ttl: put.ttl };
                    self.put_with(&put.namespace, &put.key, value, options).await?;
                }
                None => self.delete(&put.namespace, &put.key).await?,
            }
        }
        Ok(results)
    }

    /// Whether items may be given a time to live. Python `supports_ttl`.
    fn supports_ttl(&self) -> bool {
        false
    }

    /// The expiry settings, if the store expires items. Python `ttl_config`.
    fn ttl_config(&self) -> Option<TtlConfig> {
        None
    }

    /// Deletes expired items now and returns how many. Python `sweep_ttl`.
    ///
    /// The default does nothing.
    async fn sweep(&self) -> Result<usize> {
        Ok(0)
    }
}

/// Pages through [`Store::search`] collecting up to `wanted` items that pass
/// `keep`.
async fn scan<S: Store + ?Sized>(
    store: &S,
    prefix: &[String],
    keep: impl Fn(&Item) -> bool + Send,
    wanted: usize,
) -> Result<Vec<Item>> {
    const PAGE: usize = 100;
    let mut found = Vec::new();
    let mut page = 0usize;
    while wanted > 0 && found.len() < wanted {
        let items = store.search(prefix, PAGE, page.saturating_mul(PAGE)).await?;
        let last = items.len() < PAGE;
        found.extend(items.into_iter().filter(|i| keep(i)));
        if last {
            break;
        }
        page += 1;
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;
    use crate::InMemoryStore;

    /// Implements only the required methods, like stores written before
    /// `search_with` existed.
    struct Minimal(InMemoryStore);

    #[async_trait]
    impl Store for Minimal {
        async fn put(&self, namespace: &[String], key: &str, value: Value) -> Result<()> {
            self.0.put(namespace, key, value).await
        }
        async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>> {
            self.0.get(namespace, key).await
        }
        async fn delete(&self, namespace: &[String], key: &str) -> Result<()> {
            self.0.delete(namespace, key).await
        }
        async fn search(
            &self,
            prefix: &[String],
            limit: usize,
            offset: usize,
        ) -> Result<Vec<Item>> {
            self.0.search(prefix, limit, offset).await
        }
    }

    fn ns(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|p| (*p).to_owned()).collect()
    }

    #[tokio::test]
    async fn defaults_work_on_a_minimal_store() {
        let store =
            Minimal(InMemoryStore::with_config(crate::StoreConfig::default().with_clock(|| 7)));
        let namespace = ns(&["n"]);
        for i in 0..250 {
            store.put(&namespace, &format!("{i:03}"), json!({"odd": i % 2 == 1})).await.unwrap();
        }
        let odd = json!({"odd": true}).as_object().cloned().unwrap();
        let query = SearchQuery::new(["n"]).filter(odd).query("ignored").offset(100).limit(5);
        let found = store.search_with(&query).await.unwrap();
        // All writes share one time, so the order is by key.
        assert_eq!(
            found.iter().map(|f| f.key.as_str()).collect::<Vec<_>>(),
            ["201", "203", "205", "207", "209"]
        );
        assert!(found.iter().all(|f| f.score.is_none()));
        assert_eq!(store.sweep().await.unwrap(), 0);
        assert!(!store.supports_ttl() && store.ttl_config().is_none());

        store.put(&ns(&["n", "a", "b"]), "x", json!({})).await.unwrap();
        let op = ListNamespacesOp::new().prefix(["n", "*"]);
        assert_eq!(store.list_namespaces(&op).await.unwrap(), [ns(&["n", "a", "b"])]);
        assert_eq!(
            store.list_namespaces(&ListNamespacesOp::new().max_depth(1)).await.unwrap(),
            [ns(&["n"])]
        );

        let ttl = PutOptions { ttl: Ttl::After(Duration::from_secs(1)), ..Default::default() };
        assert!(store.put_with(&namespace, "t", json!({}), ttl).await.is_err());
        let bad =
            SearchQuery::new(["n"]).filter(json!({"a": {"$in": []}}).as_object().cloned().unwrap());
        assert!(store.search_with(&bad).await.is_err());
    }

    #[tokio::test]
    async fn batch_reads_before_writes() {
        let store = InMemoryStore::new();
        store.put(&ns(&["b"]), "k", json!({"v": 1})).await.unwrap();
        let results = store
            .batch(vec![
                Op::Put(PutOp::put(["b"], "k", json!({"v": 2}))),
                Op::Get(GetOp::new(["b"], "k")),
                Op::Put(PutOp::put(["b"], "k", json!({"v": 3}))),
                Op::Put(PutOp::put(["b"], "gone", json!({}))),
                Op::Put(PutOp::delete(["b"], "gone")),
                Op::Search(SearchQuery::new(["b"])),
                Op::ListNamespaces(ListNamespacesOp::new()),
            ])
            .await
            .unwrap();
        let OpResult::Item(Some(item)) = &results[1] else { panic!("{results:?}") };
        assert_eq!(item.value, json!({"v": 1}));
        assert_eq!(results[0], OpResult::Done);
        let OpResult::Items(found) = &results[5] else { panic!("{results:?}") };
        assert_eq!(found.len(), 1);
        assert_eq!(results[6], OpResult::Namespaces(vec![ns(&["b"])]));
        assert_eq!(store.get(&ns(&["b"]), "k").await.unwrap().unwrap().value, json!({"v": 3}));
        assert!(store.get(&ns(&["b"]), "gone").await.unwrap().is_none());
        let bad = store.batch(vec![Op::Get(GetOp::new(["a.b"], "k"))]).await;
        assert!(bad.is_err());
    }

    #[test]
    fn namespaces_are_validated_like_python() {
        assert!(validate_namespace(&ns(&["a", "b"])).is_ok());
        for bad in [ns(&[]), ns(&["a.b"]), ns(&[""]), ns(&["a\u{0}"]), ns(&["langgraph", "x"])] {
            assert!(validate_namespace(&bad).is_err(), "{bad:?}");
        }
        assert!(validate_namespace_labels(&ns(&[])).is_ok());
        assert!(validate_namespace_labels(&ns(&["langgraph", "*"])).is_ok());
        assert!(validate_namespace_labels(&ns(&["a", ""])).is_err());
        assert!(validate_value(&json!("x")).is_err());
    }

    #[test]
    fn items_print_like_python() {
        let item = Item {
            namespace: ns(&["a"]),
            key: "k".into(),
            value: json!({"x": 1}),
            created_at_ms: 0,
            updated_at_ms: 1_714_566_600_250,
        };
        let dict = item.to_dict();
        assert_eq!(dict["created_at"], "1970-01-01T00:00:00+00:00");
        assert_eq!(dict["updated_at"], "2024-05-01T12:30:00.250000+00:00");
        let found = SearchItem { item, score: Some(0.5) };
        assert_eq!(found.to_dict()["score"], json!(0.5));
        assert_eq!(found.key, "k");
        assert_eq!(iso_utc(951_782_400_000), "2000-02-29T00:00:00+00:00");
    }
}
