//! Long-term memory in MongoDB. Python `langgraph.store.mongodb.MongoDBStore`.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use futures::TryStreamExt;
use langchain_core::{Error, Result, SecretString};
use langgraph_checkpoint::store::index::{
    best_score, list_namespaces_in, literal_prefix, matches_filter, rank,
};
use langgraph_checkpoint::store::{validate_namespace_labels, validate_put, validate_search};
use langgraph_checkpoint::{
    Item, ListNamespacesOp, PutOptions, SearchItem, SearchQuery, Store, StoreConfig, TtlConfig,
};
use mongodb::bson::{Bson, Document, doc};
use mongodb::options::IndexOptions;
use mongodb::{Client, Collection, IndexModel};
use serde_json::Value;

use crate::saver::DEFAULT_DB_NAME;
use crate::{convert, corrupt, date, open, to_bson, to_json};

/// Python's default store collection, `persistent-store`.
pub const DEFAULT_STORE_COLLECTION: &str = "persistent-store";
/// Joins namespace labels in `namespace_str`. Python's default `sep`.
pub const NAMESPACE_SEPARATOR: &str = "/";

/// Keeps long-term memory in one MongoDB collection with the semantics of
/// [`InMemoryStore`](langgraph_checkpoint::InMemoryStore) and the document
/// layout of Python's `MongoDBStore`. Cloning shares the client.
///
/// An item is a document with `namespace` (the labels), `namespace_str`
/// (the labels joined with `/`, unique together with `key`), `key`,
/// `value`, `created_at` and `updated_at` (dates). Items with a time to
/// live also have `ttl_ms` and `expires_at` (a date); items embedded for
/// search have `embeddings`, one vector per embedded text.
///
/// As in Python, namespace labels may not contain `/`; such writes fail with
/// [`Error::InvalidInput`]. Unlike Python:
///
/// - `search` supports `offset`, orders unranked results most recently
///   updated first, and filters and ranks in Rust with the same semantics as
///   every other store, over all items under the prefix (Python uses Atlas
///   Vector Search, which plain MongoDB servers lack);
/// - reads renew the time to live by moving `expires_at`, not `updated_at`,
///   and items may have their own time to live;
/// - a TTL index on `expires_at` (see [`MongoDBStore::with_ttl_index`]) makes
///   the server delete expired items by itself, within about a minute;
///   [`Store::sweep`] deletes them at once.
#[derive(Clone)]
pub struct MongoDBStore {
    collection: Collection<Document>,
    config: StoreConfig,
    ttl_index: bool,
    secrets: Vec<SecretString>,
}

impl fmt::Debug for MongoDBStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MongoDBStore")
            .field("collection", &self.collection.namespace())
            .field("ttl", &self.config.ttl)
            .field("ttl_index", &self.ttl_index)
            .finish_non_exhaustive()
    }
}

impl MongoDBStore {
    /// Connects, uses the collection `persistent-store` of the database
    /// `checkpointing_db` and creates the indexes. Python
    /// `MongoDBStore.from_conn_string`.
    pub async fn connect(uri: &SecretString, config: StoreConfig) -> Result<Self> {
        Self::connect_to(uri, DEFAULT_DB_NAME, DEFAULT_STORE_COLLECTION, config).await
    }

    /// Connects, uses this collection and creates the indexes.
    pub async fn connect_to(
        uri: &SecretString,
        db_name: &str,
        collection: &str,
        config: StoreConfig,
    ) -> Result<Self> {
        let (client, secrets) = open(uri).await?;
        let mut store = Self::new(client.database(db_name).collection(collection), config);
        store.secrets = secrets;
        store.setup().await?;
        Ok(store)
    }

    /// Uses a collection of a client you configured yourself. Call
    /// [`MongoDBStore::setup`] before first use.
    pub fn new(collection: Collection<Document>, config: StoreConfig) -> Self {
        Self { collection, config, ttl_index: true, secrets: Vec::new() }
    }

    /// Uses `collection` of `db_name` on `client`. Call
    /// [`MongoDBStore::setup`] before first use.
    pub fn from_client(
        client: &Client,
        db_name: &str,
        collection: &str,
        config: StoreConfig,
    ) -> Self {
        Self::new(client.database(db_name).collection(collection), config)
    }

    /// Whether [`MongoDBStore::setup`] creates a TTL index on `expires_at`, so
    /// that the server deletes expired items by itself (default `true`, as
    /// Python's TTL index). Without it, expired items stay until
    /// [`Store::sweep`]; turn it off when the store's clock is not the real
    /// time.
    #[must_use]
    pub fn with_ttl_index(mut self, enabled: bool) -> Self {
        self.ttl_index = enabled;
        self
    }

    /// The collection.
    pub fn collection(&self) -> &Collection<Document> {
        &self.collection
    }

    /// Creates the unique index on `namespace_str` and `key` and, if enabled,
    /// the TTL index. Idempotent.
    pub async fn setup(&self) -> Result<()> {
        let unique = IndexModel::builder()
            .keys(doc! {"namespace_str": 1, "key": 1})
            .options(IndexOptions::builder().unique(true).build())
            .build();
        self.collection.create_index(unique).await.map_err(|e| self.error(e))?;
        if self.ttl_index {
            let expiring = IndexModel::builder()
                .keys(doc! {"expires_at": 1})
                .options(IndexOptions::builder().expire_after(Duration::ZERO).build())
                .build();
            self.collection.create_index(expiring).await.map_err(|e| self.error(e))?;
        }
        Ok(())
    }

    fn error(&self, error: mongodb::error::Error) -> Error {
        convert(error, &self.secrets)
    }

    async fn find(&self, filter: Document, with_vectors: bool) -> Result<Vec<Document>> {
        let mut projection = doc! {"_id": 0};
        if !with_vectors {
            projection.insert("embeddings", 0);
        }
        self.collection
            .find(filter)
            .projection(projection)
            .await
            .map_err(|e| self.error(e))?
            .try_collect()
            .await
            .map_err(|e| self.error(e))
    }

    /// Renews the expiry of the items matching `filter` that have a time to
    /// live.
    async fn refresh(&self, mut filter: Document, now: u64) -> Result<()> {
        filter.insert("ttl_ms", doc! {"$type": "long"});
        let update = vec![doc! {"$set": {"expires_at": {"$add": [date(now), "$ttl_ms"]}}}];
        self.collection.update_many(filter, update).await.map_err(|e| self.error(e))?;
        Ok(())
    }

    /// Hides expired items when the configuration asks for it.
    fn visible(&self, filter: &mut Document, now: u64) {
        if self.config.ttl.omit_expired {
            filter.insert(
                "$or",
                vec![doc! {"expires_at": Bson::Null}, doc! {"expires_at": {"$gt": date(now)}}],
            );
        }
    }
}

/// Namespaces are looked up by their joined form, which is exact because
/// labels with the separator are never stored.
fn joined(namespace: &[String]) -> Option<String> {
    if namespace.iter().any(|label| label.contains(NAMESPACE_SEPARATOR)) {
        return None;
    }
    Some(namespace.join(NAMESPACE_SEPARATOR))
}

/// Matches the joined namespaces under `prefix` with an anchored regular
/// expression, which the index on `namespace_str` serves.
fn under(prefix: &[String]) -> Option<Document> {
    let joined = joined(prefix)?;
    if prefix.is_empty() {
        return Some(Document::new());
    }
    let pattern = format!("^{}(/|$)", regex_escape(&joined));
    Some(doc! {"namespace_str": {"$regex": pattern}})
}

fn regex_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if "\\^$.|?*+()[]{}-/#&~ ".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

fn millis(document: &Document, field: &str) -> Result<u64> {
    let date = document.get_datetime(field).map_err(|_| corrupt("item"))?;
    Ok(u64::try_from(date.timestamp_millis()).unwrap_or(0))
}

fn item(document: &Document) -> Result<Item> {
    let namespace = document
        .get_array("namespace")
        .map_err(|_| corrupt("item"))?
        .iter()
        .map(|label| label.as_str().map(str::to_owned).ok_or_else(|| corrupt("namespace")))
        .collect::<Result<Vec<_>>>()?;
    Ok(Item {
        namespace,
        key: document.get_str("key").map_err(|_| corrupt("item"))?.to_owned(),
        value: to_json(document.get("value").ok_or_else(|| corrupt("item"))?)?,
        created_at_ms: millis(document, "created_at")?,
        updated_at_ms: millis(document, "updated_at")?,
    })
}

fn vectors(document: &Document) -> Vec<Vec<f32>> {
    let Ok(all) = document.get_array("embeddings") else { return Vec::new() };
    all.iter()
        .filter_map(Bson::as_array)
        .map(|vector| vector.iter().filter_map(Bson::as_f64).map(|x| x as f32).collect())
        .collect()
}

fn literal(value: impl Into<Bson>) -> Document {
    doc! {"$literal": value.into()}
}

#[async_trait]
impl Store for MongoDBStore {
    async fn put(&self, namespace: &[String], key: &str, value: Value) -> Result<()> {
        self.put_with(namespace, key, value, PutOptions::default()).await
    }

    async fn put_with(
        &self,
        namespace: &[String],
        key: &str,
        value: Value,
        options: PutOptions,
    ) -> Result<()> {
        validate_put(self, namespace, &value, options.ttl)?;
        let joined = joined(namespace).ok_or_else(|| {
            Error::InvalidInput(format!(
                "namespace labels cannot contain `{NAMESPACE_SEPARATOR}` in MongoDB"
            ))
        })?;
        let stored = to_bson(&value)?;
        let vectors = self.config.embed_value(&value, &options.index).await?;
        let now = self.config.now();
        let ttl = self.config.ttl_ms(options.ttl);
        let embeddings: Vec<Bson> = vectors
            .iter()
            .map(|v| Bson::Array(v.iter().map(|x| Bson::Double(f64::from(*x))).collect()))
            .collect();
        let labels: Vec<Bson> = namespace.iter().map(|l| Bson::String(l.clone())).collect();
        let ttl_ms =
            ttl.map_or(Bson::Null, |ttl| Bson::Int64(i64::try_from(ttl).unwrap_or(i64::MAX)));
        let expires = ttl.map_or(Bson::Null, |ttl| date(now.saturating_add(ttl)));
        // A pipeline keeps `created_at` of an existing item in the same
        // atomic upsert; `$literal` keeps user data from being read as
        // expressions.
        let update = vec![doc! {"$set": {
            "namespace": literal(labels),
            "namespace_str": literal(joined.clone()),
            "key": literal(key),
            "value": literal(stored),
            "created_at": {"$ifNull": ["$created_at", date(now)]},
            "updated_at": date(now),
            "ttl_ms": ttl_ms,
            "expires_at": expires,
            "embeddings": literal(embeddings),
        }}];
        self.collection
            .update_one(doc! {"namespace_str": joined, "key": key}, update)
            .upsert(true)
            .await
            .map_err(|e| self.error(e))?;
        Ok(())
    }

    async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>> {
        self.get_with(namespace, key, None).await
    }

    async fn get_with(
        &self,
        namespace: &[String],
        key: &str,
        refresh_ttl: Option<bool>,
    ) -> Result<Option<Item>> {
        validate_namespace_labels(namespace)?;
        let Some(joined) = joined(namespace) else { return Ok(None) };
        let now = self.config.now();
        let mut filter = doc! {"namespace_str": joined, "key": key};
        self.visible(&mut filter, now);
        let found = self
            .collection
            .find_one(filter.clone())
            .projection(doc! {"embeddings": 0})
            .await
            .map_err(|e| self.error(e))?;
        let Some(found) = found else { return Ok(None) };
        if self.config.refresh(refresh_ttl) {
            self.refresh(filter, now).await?;
        }
        item(&found).map(Some)
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<()> {
        validate_namespace_labels(namespace)?;
        let Some(joined) = joined(namespace) else { return Ok(()) };
        self.collection
            .delete_one(doc! {"namespace_str": joined, "key": key})
            .await
            .map_err(|e| self.error(e))?;
        Ok(())
    }

    async fn search(&self, prefix: &[String], limit: usize, offset: usize) -> Result<Vec<Item>> {
        let query = SearchQuery { prefix: prefix.to_vec(), limit, offset, ..Default::default() };
        Ok(self.search_with(&query).await?.into_iter().map(|found| found.item).collect())
    }

    async fn search_with(&self, query: &SearchQuery) -> Result<Vec<SearchItem>> {
        validate_search(query)?;
        let vector = self.config.embed_query(query.query.as_deref()).await?;
        let Some(mut filter) = under(&query.prefix) else { return Ok(Vec::new()) };
        let now = self.config.now();
        self.visible(&mut filter, now);
        let documents = self.find(filter, vector.is_some()).await?;
        let mut candidates = Vec::with_capacity(documents.len());
        for document in &documents {
            let found = item(document)?;
            if query.filter.as_ref().is_none_or(|f| matches_filter(&found.value, f)) {
                let score = vector.as_deref().and_then(|v| best_score(&vectors(document), v));
                candidates.push((found, score));
            }
        }
        let found = rank(candidates, vector.is_some(), query.offset, query.limit);
        if self.config.refresh(query.refresh_ttl) && !found.is_empty() {
            let hits: Vec<Document> = found
                .iter()
                .filter_map(|hit| {
                    let joined = joined(&hit.item.namespace)?;
                    Some(doc! {"namespace_str": joined, "key": &hit.item.key})
                })
                .collect();
            self.refresh(doc! {"$or": hits}, now).await?;
        }
        Ok(found)
    }

    async fn list_namespaces(&self, op: &ListNamespacesOp) -> Result<Vec<Vec<String>>> {
        op.match_conditions.iter().try_for_each(|c| validate_namespace_labels(&c.path))?;
        let Some(mut filter) = under(&literal_prefix(op)) else { return Ok(Vec::new()) };
        self.visible(&mut filter, self.config.now());
        let found =
            self.collection.distinct("namespace_str", filter).await.map_err(|e| self.error(e))?;
        let namespaces = found
            .iter()
            .map(|joined| {
                let joined = joined.as_str().ok_or_else(|| corrupt("namespace"))?;
                Ok(joined.split(NAMESPACE_SEPARATOR).map(str::to_owned).collect())
            })
            .collect::<Result<Vec<Vec<String>>>>()?;
        Ok(list_namespaces_in(namespaces, op))
    }

    fn supports_ttl(&self) -> bool {
        true
    }

    fn ttl_config(&self) -> Option<TtlConfig> {
        Some(self.config.ttl)
    }

    async fn sweep(&self) -> Result<usize> {
        let now = self.config.now();
        let deleted = self
            .collection
            .delete_many(doc! {"expires_at": {"$lte": date(now)}})
            .await
            .map_err(|e| self.error(e))?;
        Ok(usize::try_from(deleted.deleted_count).unwrap_or(usize::MAX))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefixes_are_anchored_and_escaped() {
        let ns = |p: &[&str]| p.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        assert_eq!(under(&ns(&[])), Some(Document::new()));
        assert_eq!(under(&ns(&["a/b"])), None);
        let filter = under(&ns(&["a.b", "c"])).unwrap_or_default();
        let pattern = filter.get_document("namespace_str").and_then(|d| d.get_str("$regex"));
        assert_eq!(pattern, Ok(r"^a\.b\/c(/|$)"));
    }
}
