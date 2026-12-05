//! The vector store.

use std::sync::Arc;

use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt, stream};
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use mongodb::bson::oid::ObjectId;
use mongodb::bson::{self, Bson, doc};
use mongodb::error::{ErrorKind, RETRYABLE_WRITE_ERROR, TRANSIENT_TRANSACTION_ERROR};
use mongodb::{Client, Collection, SearchIndexModel, SearchIndexType};
use serde_json::{Map, Value};

use crate::filter::check_key;
use crate::{
    DEFAULT_EMBEDDING_KEY, DEFAULT_INDEX_NAME, DEFAULT_TEXT_KEY, MongoFilter, URI_VARIABLE,
};

const PROVIDER: &str = "mongodb";
/// Field the search pipeline puts the score in; removed from the metadata.
pub const SCORE_FIELD: &str = "_vectorSearchScore";
/// How many more hits to fetch when a closure filter will discard some.
const OVERFETCH: usize = 4;
/// Largest `numCandidates` and `limit` Atlas accepts.
const MAX_CANDIDATES: usize = 10_000;
/// `numCandidates` per hit asked for, unless set.
const CANDIDATES_PER_HIT: usize = 10;
/// Writes in flight at once.
const CONCURRENT_WRITES: usize = 16;
/// Ids per delete command.
const DELETE_BATCH: usize = 1000;

/// The similarity of a vector search index, fixed when it is created.
/// Atlas normalizes scores so that higher is closer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MongoSimilarity {
    /// Cosine (the default); scores are `(1 + cosine) / 2`.
    #[default]
    Cosine,
    /// Euclidean distance; scores are `1 / (1 + distance)`.
    Euclidean,
    /// Dot product of unit vectors; scores are `(1 + dot) / 2`.
    DotProduct,
}

impl MongoSimilarity {
    fn name(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::Euclidean => "euclidean",
            Self::DotProduct => "dotProduct",
        }
    }
}

/// A [`VectorStore`] on a MongoDB Atlas collection with a vector search
/// index, as `MongoDBAtlasVectorSearch` of `@langchain/mongodb`.
///
/// Each document is stored with its id as `_id`, its text under `text`, its
/// embedding under `embedding` (keys configurable) and its metadata at the
/// top level. Writes replace the document with the same `_id` (upsert);
/// documents without an id get a random UUID. Searches run the
/// `$vectorSearch` aggregation stage on the index named `default` unless
/// changed with [`with_index_name`](Self::with_index_name); create it with
/// [`create_vector_search_index`](Self::create_vector_search_index) or in
/// the Atlas UI. Atlas builds indexes asynchronously, so new documents and
/// new indexes become searchable after a short delay.
///
/// Metadata keys must not start with `$`, contain NUL or a `.`, nor be
/// `_id`, the text or embedding key, or [`SCORE_FIELD`]. Integers above
/// `i64::MAX` are refused.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) sends a [`MongoFilter`] (or
/// [`with_mql_filter`](Self::with_mql_filter) any MQL document) as the
/// `filter` of `$vectorSearch`, applied before ranking; its fields must be
/// indexed as `filter` fields. [`with_post_filter_pipeline`](Self::with_post_filter_pipeline)
/// adds stages after the search. The closure passed to
/// [`VectorStore::similarity_search`] runs here: the store fetches `k * 4`
/// results, applies it and keeps the best `k`.
///
/// # Scores
///
/// The `vectorSearchScore` of Atlas, higher is closer (see
/// [`MongoSimilarity`]).
#[derive(Clone)]
pub struct MongoDBAtlasVectorSearch {
    collection: Collection<bson::Document>,
    embeddings: Arc<dyn Embeddings>,
    secrets: Vec<SecretString>,
    settings: Settings,
}

/// Everything about documents and queries that needs no server.
#[derive(Clone)]
pub(crate) struct Settings {
    index_name: String,
    text_key: String,
    embedding_key: String,
    num_candidates: Option<usize>,
    filter: Option<bson::Document>,
    post_filter: Vec<bson::Document>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            index_name: DEFAULT_INDEX_NAME.into(),
            text_key: DEFAULT_TEXT_KEY.into(),
            embedding_key: DEFAULT_EMBEDDING_KEY.into(),
            num_candidates: None,
            filter: None,
            post_filter: Vec::new(),
        }
    }
}

impl Settings {
    /// The definition of a vector search index for this store: the
    /// embedding field, plus `filter` fields for `filter_paths`.
    pub(crate) fn vector_index_definition(
        &self,
        dimensions: usize,
        similarity: MongoSimilarity,
        filter_paths: &[&str],
    ) -> Result<bson::Document> {
        if dimensions == 0 || dimensions > 8192 {
            return Err(Error::InvalidInput("dimensions must be between 1 and 8192".into()));
        }
        let mut fields = vec![Bson::Document(doc! {
            "type": "vector",
            "path": &self.embedding_key,
            "numDimensions": dimensions as i64,
            "similarity": similarity.name(),
        })];
        for path in filter_paths {
            check_key(path)?;
            fields.push(Bson::Document(doc! {"type": "filter", "path": *path}));
        }
        Ok(doc! {"fields": fields})
    }

    /// The BSON document stored for `document`, with `id` and `vector`.
    pub(crate) fn to_record(
        &self,
        id: &str,
        document: &Document,
        vector: &[f32],
    ) -> Result<bson::Document> {
        let mut record = bson::Document::new();
        record.insert("_id", id);
        for (key, value) in &document.metadata {
            self.check_metadata_key(key)?;
            record.insert(key.clone(), to_bson(value)?);
        }
        record.insert(self.text_key.clone(), document.page_content.clone());
        let vector: Vec<Bson> = vector.iter().map(|&x| Bson::Double(f64::from(x))).collect();
        record.insert(self.embedding_key.clone(), vector);
        Ok(record)
    }

    fn check_metadata_key(&self, key: &str) -> Result<()> {
        check_field(key)?;
        if key == "_id" || *key == self.text_key || *key == self.embedding_key || key == SCORE_FIELD
        {
            return Err(Error::InvalidInput(format!(
                "metadata key {key:?} is used by the store itself"
            )));
        }
        Ok(())
    }

    /// Checks ids and metadata before anything is embedded or written, and
    /// returns the ids to write.
    pub(crate) fn check_documents(&self, documents: &[Document]) -> Result<Vec<String>> {
        documents
            .iter()
            .map(|document| {
                for (key, value) in &document.metadata {
                    self.check_metadata_key(key)?;
                    to_bson(value)?;
                }
                match &document.id {
                    Some(id) if id.is_empty() => {
                        Err(Error::InvalidInput("document ids must not be empty".into()))
                    }
                    Some(id) => Ok(id.clone()),
                    None => Ok(fresh_id()),
                }
            })
            .collect()
    }

    /// The aggregation pipeline of a search for `limit` hits.
    pub(crate) fn search_pipeline(
        &self,
        vector: &[f32],
        limit: usize,
        with_vectors: bool,
    ) -> Vec<bson::Document> {
        let limit = limit.clamp(1, MAX_CANDIDATES);
        let candidates = self
            .num_candidates
            .unwrap_or(limit.saturating_mul(CANDIDATES_PER_HIT))
            .clamp(limit, MAX_CANDIDATES);
        let query: Vec<f64> = vector.iter().map(|&x| f64::from(x)).collect();
        let mut search = doc! {
            "index": &self.index_name,
            "path": &self.embedding_key,
            "queryVector": query,
            "numCandidates": candidates as i64,
            "limit": limit as i64,
        };
        if let Some(filter) = &self.filter {
            search.insert("filter", filter.clone());
        }
        let mut pipeline = vec![
            doc! {"$vectorSearch": search},
            doc! {"$set": {SCORE_FIELD: {"$meta": "vectorSearchScore"}}},
        ];
        if !with_vectors {
            pipeline.push(doc! {"$project": {&self.embedding_key: 0}});
        }
        pipeline.extend(self.post_filter.iter().cloned());
        pipeline
    }

    /// Turns a stored (and scored) BSON document back into a hit.
    pub(crate) fn record_to_hit(
        &self,
        mut record: bson::Document,
        with_vectors: bool,
    ) -> Result<ScoredVector> {
        let id = record.remove("_id").map(|id| match id {
            Bson::String(id) => id,
            Bson::ObjectId(id) => id.to_hex(),
            other => match other.into_relaxed_extjson() {
                Value::String(id) => id,
                other => other.to_string(),
            },
        });
        let page_content = match record.remove(&self.text_key) {
            Some(Bson::String(text)) => text,
            _ => String::new(),
        };
        let score = match record.remove(SCORE_FIELD) {
            Some(Bson::Double(score)) => score as f32,
            Some(Bson::Int32(score)) => score as f32,
            Some(Bson::Int64(score)) => score as f32,
            _ => 0.0,
        };
        let stored = record.remove(&self.embedding_key);
        let vector = if with_vectors {
            stored.as_ref().and_then(read_vector).ok_or_else(|| {
                Error::Parse("MongoDB returned a document without its embedding".into())
            })?
        } else {
            Vec::new()
        };
        let metadata = match Bson::Document(record).into_relaxed_extjson() {
            Value::Object(metadata) => metadata,
            _ => Map::new(),
        };
        Ok(ScoredVector { document: Document { id, page_content, metadata }, score, vector })
    }
}

impl MongoDBAtlasVectorSearch {
    /// Uses a collection from a client you configured yourself.
    pub fn new(collection: Collection<bson::Document>, embeddings: Arc<dyn Embeddings>) -> Self {
        Self { collection, embeddings, secrets: Vec::new(), settings: Settings::default() }
    }

    /// Connects with a connection string, such as the `mongodb+srv://` URI
    /// of an Atlas cluster, and uses `collection` of `database`. The URI and
    /// its password are removed from error messages.
    pub async fn connect(
        uri: &SecretString,
        database: &str,
        collection: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        check_name("database names", database, "/\\. \"$")?;
        check_name("collection names", collection, "$")?;
        let mut secrets = vec![SecretString::new(uri.expose().trim())];
        secrets.extend(uri_password(uri.expose()).map(SecretString::new));
        let client = match Client::with_uri_str(uri.expose().trim()).await {
            Ok(client) => client,
            Err(error) => return Err(convert_error(error, &secrets)),
        };
        let collection = client.database(database).collection(collection);
        let mut store = Self::new(collection, embeddings);
        store.secrets = secrets;
        Ok(store)
    }

    /// Connects with the connection string in [`URI_VARIABLE`].
    pub async fn from_env(
        database: &str,
        collection: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        let uri = SecretString::from_env(URI_VARIABLE)?;
        Self::connect(&uri, database, collection, embeddings).await
    }

    /// The collection the store uses.
    pub fn collection(&self) -> &Collection<bson::Document> {
        &self.collection
    }

    /// Searches with the vector search index of this name instead of
    /// `default`.
    pub fn with_index_name(mut self, name: &str) -> Result<Self> {
        if name.is_empty() || name.len() > 64 {
            return Err(Error::InvalidInput("index names must be 1 to 64 bytes".into()));
        }
        self.settings.index_name = name.into();
        Ok(self)
    }

    /// Keeps the text in this field instead of `text`.
    pub fn with_text_key(mut self, key: &str) -> Result<Self> {
        check_field(key)?;
        self.settings.text_key = key.into();
        Ok(self)
    }

    /// Keeps the embedding in this field instead of `embedding`.
    pub fn with_embedding_key(mut self, key: &str) -> Result<Self> {
        check_field(key)?;
        self.settings.embedding_key = key.into();
        Ok(self)
    }

    /// Sets `numCandidates`: the nearest neighbors Atlas considers. It is
    /// raised to the number of hits asked for and capped at 10,000; the
    /// default is ten per hit.
    #[must_use]
    pub fn with_num_candidates(mut self, num_candidates: usize) -> Self {
        self.settings.num_candidates = Some(num_candidates);
        self
    }

    /// Sends this filter with every search.
    pub fn with_filter(mut self, filter: MongoFilter) -> Result<Self> {
        self.settings.filter = (!filter.is_empty()).then(|| filter.to_document()).transpose()?;
        Ok(self)
    }

    /// Sends this MQL document as the pre-filter of every search.
    #[must_use]
    pub fn with_mql_filter(mut self, filter: bson::Document) -> Self {
        self.settings.filter = Some(filter);
        self
    }

    /// Appends these aggregation stages after the search and scoring, for
    /// example a `$match` on fields that are not indexed.
    #[must_use]
    pub fn with_post_filter_pipeline(mut self, stages: Vec<bson::Document>) -> Self {
        self.settings.post_filter = stages;
        self
    }

    /// The definition of a vector search index for this store: the
    /// embedding field, plus `filter` fields for `filter_paths`.
    pub fn vector_index_definition(
        &self,
        dimensions: usize,
        similarity: MongoSimilarity,
        filter_paths: &[&str],
    ) -> Result<bson::Document> {
        self.settings.vector_index_definition(dimensions, similarity, filter_paths)
    }

    /// The aggregation pipeline of a search for `limit` hits: `$vectorSearch`,
    /// the score into [`SCORE_FIELD`], the embedding left out unless
    /// `with_vectors`, then the post-filter stages.
    pub fn search_pipeline(
        &self,
        vector: &[f32],
        limit: usize,
        with_vectors: bool,
    ) -> Vec<bson::Document> {
        self.settings.search_pipeline(vector, limit, with_vectors)
    }

    /// Creates the vector search index (`createSearchIndexes`) and returns
    /// its name. Atlas, and MongoDB 8.2 and later, support it; Atlas builds
    /// the index in the background, so searches find documents only once it
    /// is ready.
    pub async fn create_vector_search_index(
        &self,
        dimensions: usize,
        similarity: MongoSimilarity,
        filter_paths: &[&str],
    ) -> Result<String> {
        let definition =
            self.settings.vector_index_definition(dimensions, similarity, filter_paths)?;
        let model = SearchIndexModel::builder()
            .definition(definition)
            .name(self.settings.index_name.clone())
            .index_type(SearchIndexType::VectorSearch)
            .build();
        self.collection.create_search_index(model).await.map_err(|e| self.error(e))
    }

    fn error(&self, error: mongodb::error::Error) -> Error {
        convert_error(error, &self.secrets)
    }

    /// Stores documents with vectors computed elsewhere, returning their ids.
    pub async fn add_vectors(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        let ids = self.settings.check_documents(&documents)?;
        check_vectors(&vectors, documents.len())?;
        let records = ids
            .iter()
            .zip(&documents)
            .zip(&vectors)
            .map(|((id, document), vector)| self.settings.to_record(id, document, vector))
            .collect::<Result<Vec<_>>>()?;
        // Owned values only, so the futures do not borrow from this call.
        let writes = ids.iter().cloned().zip(records).map(|(id, record)| {
            let (collection, secrets) = (self.collection.clone(), self.secrets.clone());
            async move {
                collection
                    .replace_one(doc! {"_id": id}, record)
                    .upsert(true)
                    .await
                    .map(|_| ())
                    .map_err(|e| convert_error(e, &secrets))
            }
        });
        stream::iter(writes).buffer_unordered(CONCURRENT_WRITES).try_collect::<Vec<()>>().await?;
        Ok(ids)
    }

    /// Searches with a vector computed elsewhere.
    pub async fn search_by_vector(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let hits = self.query(vector, k, filter, false).await?;
        Ok(hits
            .into_iter()
            .map(|hit| ScoredDocument { document: hit.document, score: hit.score })
            .collect())
    }

    /// Searches with a vector computed elsewhere and also returns the stored
    /// vectors.
    pub async fn search_by_vector_with_vectors(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredVector>> {
        self.query(vector, k, filter, true).await
    }

    async fn query(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
        with_vectors: bool,
    ) -> Result<Vec<ScoredVector>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        check_vector(vector)?;
        let limit = if filter.is_some() { k.saturating_mul(OVERFETCH) } else { k };
        let pipeline = self.settings.search_pipeline(vector, limit, with_vectors);
        let mut cursor = self.collection.aggregate(pipeline).await.map_err(|e| self.error(e))?;
        let mut hits = Vec::with_capacity(k);
        while let Some(record) = cursor.try_next().await.map_err(|e| self.error(e))? {
            let hit = self.settings.record_to_hit(record, with_vectors)?;
            if filter.is_some_and(|keep| !keep(&hit.document)) {
                continue;
            }
            hits.push(hit);
            if hits.len() == k {
                break;
            }
        }
        Ok(hits)
    }

    /// The `_id` values that `ids` may be stored under: the strings
    /// themselves, plus the `ObjectId` of each 24-digit hex string, for
    /// documents written by other tools.
    pub fn id_values(ids: &[String]) -> Vec<Bson> {
        let mut values: Vec<Bson> = Vec::with_capacity(ids.len());
        for id in ids {
            values.push(Bson::String(id.clone()));
            if let Ok(oid) = ObjectId::parse_str(id) {
                values.push(Bson::ObjectId(oid));
            }
        }
        values
    }
}

#[async_trait]
impl VectorStore for MongoDBAtlasVectorSearch {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        self.settings.check_documents(&documents)?;
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.add_vectors(documents, vectors).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        for chunk in ids.chunks(DELETE_BATCH) {
            let filter = doc! {"_id": {"$in": Self::id_values(chunk)}};
            self.collection.delete_many(filter).await.map_err(|e| self.error(e))?;
        }
        Ok(())
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let vector = self.embeddings.embed_query(query).await?;
        self.search_by_vector(&vector, k, filter).await
    }

    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let query_vector = self.embeddings.embed_query(query).await?;
        let hits = self.search_by_vector_with_vectors(&query_vector, k, filter).await?;
        Ok(VectorCandidates { query_vector, hits })
    }
}

/// A JSON value as BSON: integers become `Int64`, other numbers `Double`.
pub(crate) fn to_bson(value: &Value) -> Result<Bson> {
    Ok(match value {
        Value::Null => Bson::Null,
        Value::Bool(b) => Bson::Boolean(*b),
        Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => Bson::Int64(i),
            (None, Some(f)) if n.is_f64() && f.is_finite() => Bson::Double(f),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "the number {n} cannot be stored in MongoDB"
                )));
            }
        },
        Value::String(s) => Bson::String(s.clone()),
        Value::Array(items) => Bson::Array(items.iter().map(to_bson).collect::<Result<_>>()?),
        Value::Object(map) => {
            let mut document = bson::Document::new();
            for (key, value) in map {
                if key.starts_with('$') || key.contains('\0') {
                    return Err(Error::InvalidInput(format!(
                        "nested key {:?} cannot be stored in MongoDB",
                        key.chars().take(64).collect::<String>()
                    )));
                }
                document.insert(key.clone(), to_bson(value)?);
            }
            Bson::Document(document)
        }
    })
}

/// A top-level field name: as for filter keys, and without dots.
fn check_field(key: &str) -> Result<()> {
    check_key(key)?;
    if key.contains('.') {
        return Err(Error::InvalidInput(format!(
            "field names must not contain `.`, got {:?}",
            key.chars().take(64).collect::<String>()
        )));
    }
    Ok(())
}

fn check_name(what: &str, name: &str, forbidden: &str) -> Result<()> {
    if name.is_empty()
        || name.len() > 255
        || name.contains('\0')
        || name.contains(|c| forbidden.contains(c))
    {
        return Err(Error::InvalidInput(format!(
            "{what} must be 1 to 255 bytes without NUL or any of {forbidden:?}"
        )));
    }
    Ok(())
}

fn read_vector(value: &Bson) -> Option<Vec<f32>> {
    let Bson::Array(items) = value else { return None };
    items
        .iter()
        .map(|item| match item {
            Bson::Double(x) => Some(*x as f32),
            Bson::Int32(x) => Some(*x as f32),
            Bson::Int64(x) => Some(*x as f32),
            _ => None,
        })
        .collect()
}

/// The password of a `mongodb://user:password@host` URI, as written.
fn uri_password(uri: &str) -> Option<String> {
    let rest = uri.trim().split_once("://")?.1;
    let authority = rest.split(['/', '?']).next()?;
    let userinfo = authority.rsplit_once('@')?.0;
    let password = userinfo.split_once(':')?.1;
    (!password.is_empty()).then(|| password.to_owned())
}

pub(crate) fn convert_error(error: mongodb::error::Error, secrets: &[SecretString]) -> Error {
    let retryable = error.contains_label(RETRYABLE_WRITE_ERROR)
        || error.contains_label(TRANSIENT_TRANSACTION_ERROR)
        || matches!(
            *error.kind,
            ErrorKind::Io(_)
                | ErrorKind::ServerSelection { .. }
                | ErrorKind::ConnectionPoolCleared { .. }
        );
    let mut message: String = error.to_string().chars().take(2000).collect();
    for secret in secrets.iter().map(SecretString::expose).filter(|s| !s.is_empty()) {
        message = message.replace(secret, "[REDACTED]");
    }
    Error::Provider {
        provider: PROVIDER.into(),
        status: None,
        message,
        retryable,
        retry_after: None,
    }
}

fn check_vector(vector: &[f32]) -> Result<()> {
    if vector.is_empty() || !vector.iter().all(|x| x.is_finite()) {
        return Err(Error::InvalidInput("vector is empty or not finite".into()));
    }
    Ok(())
}

fn check_vectors(vectors: &[Vec<f32>], documents: usize) -> Result<()> {
    if vectors.len() != documents {
        return Err(Error::InvalidInput(format!(
            "got {} vectors for {documents} documents",
            vectors.len()
        )));
    }
    let Some(dimension) = vectors.first().map(Vec::len) else { return Ok(()) };
    for vector in vectors {
        check_vector(vector)?;
        if vector.len() != dimension {
            return Err(Error::InvalidInput(format!(
                "vectors have different dimensions: {dimension} and {}",
                vector.len()
            )));
        }
    }
    Ok(())
}

/// A random version 4 UUID.
pub(crate) fn fresh_id() -> String {
    let bits = fastrand::u128(..) & !(0xF << 76) & !(0x3 << 62) | (0x4 << 76) | (0x2 << 62);
    let hex = format!("{bits:032x}");
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn converts_json_to_bson() {
        assert_eq!(to_bson(&Value::from(3)).unwrap(), Bson::Int64(3));
        assert_eq!(to_bson(&Value::from(u64::from(u32::MAX))).unwrap(), Bson::Int64(4_294_967_295));
        assert_eq!(to_bson(&Value::from(0.5)).unwrap(), Bson::Double(0.5));
        assert!(to_bson(&Value::from(u64::MAX)).is_err());
        assert!(to_bson(&serde_json::json!({"$set": 1})).is_err());
        assert_eq!(
            to_bson(&serde_json::json!({"a": [1, "x", null, true]})).unwrap(),
            Bson::Document(doc! {"a": [1_i64, "x", Bson::Null, true]})
        );
    }

    #[test]
    fn finds_uri_passwords() {
        assert_eq!(uri_password("mongodb+srv://u:p%40ss@c.mongodb.net/?x=1").unwrap(), "p%40ss");
        assert_eq!(uri_password("mongodb://u:pw@h1:27017,h2/db").unwrap(), "pw");
        assert!(uri_password("mongodb://localhost:27017").is_none());
        assert!(uri_password("mongodb://user@host").is_none());
    }

    #[test]
    fn checks_names() {
        assert!(check_name("x", "db_1", "/\\. \"$").is_ok());
        for bad in ["", "a.b", "a/b", "a$b", "a\0"] {
            assert!(check_name("x", bad, "/\\. \"$").is_err(), "{bad:?}");
        }
        assert!(check_field("a.b").is_err() && check_field("ok").is_ok());
        assert!(read_vector(&Bson::Array(vec![Bson::Double(1.0), Bson::Int32(2)])).is_some());
        assert!(read_vector(&Bson::String("x".into())).is_none());
    }

    #[test]
    fn builds_the_search_pipeline() {
        let mut settings = Settings::default();
        let pipeline = settings.search_pipeline(&[0.5, -1.0], 3, false);
        assert_eq!(
            pipeline,
            vec![
                doc! {"$vectorSearch": {
                    "index": "default",
                    "path": "embedding",
                    "queryVector": [0.5, -1.0],
                    "numCandidates": 30_i64,
                    "limit": 3_i64,
                }},
                doc! {"$set": {SCORE_FIELD: {"$meta": "vectorSearchScore"}}},
                doc! {"$project": {"embedding": 0}},
            ]
        );

        settings.index_name = "vec_idx".into();
        settings.embedding_key = "vec".into();
        settings.num_candidates = Some(2);
        settings.filter = Some(MongoFilter::new().eq("lang", "en").to_document().unwrap());
        settings.post_filter = vec![doc! {"$match": {"year": {"$gt": 2000}}}];
        let pipeline = settings.search_pipeline(&[1.0], 20_000, true);
        let search = pipeline[0].get_document("$vectorSearch").unwrap();
        assert_eq!(search.get_str("index").unwrap(), "vec_idx");
        assert_eq!(search.get_str("path").unwrap(), "vec");
        assert_eq!(search.get_i64("limit").unwrap(), 10_000, "capped");
        assert_eq!(search.get_i64("numCandidates").unwrap(), 10_000, "at least the limit");
        assert_eq!(search.get_document("filter").unwrap(), &doc! {"lang": {"$eq": "en"}});
        assert_eq!(pipeline.len(), 3, "no projection when vectors are wanted");
        assert_eq!(pipeline[2], doc! {"$match": {"year": {"$gt": 2000}}});
    }

    #[test]
    fn writes_and_reads_records() {
        let settings = Settings::default();
        let document = Document::new("hello")
            .with_metadata("lang", "en")
            .with_metadata("year", 2024)
            .with_metadata("tags", serde_json::json!(["a", "b"]));
        let record = settings.to_record("id-1", &document, &[1.0, 0.5]).unwrap();
        assert_eq!(
            record,
            doc! {
                "_id": "id-1", "lang": "en", "tags": ["a", "b"], "year": 2024_i64,
                "text": "hello", "embedding": [1.0, 0.5],
            }
        );

        let mut scored = record.clone();
        scored.insert(SCORE_FIELD, 0.75);
        let hit = settings.record_to_hit(scored.clone(), true).unwrap();
        assert_eq!(hit.document.id.as_deref(), Some("id-1"));
        assert_eq!(hit.document.page_content, "hello");
        assert_eq!(hit.document.metadata, document.metadata);
        assert_eq!(hit.score, 0.75);
        assert_eq!(hit.vector, [1.0, 0.5]);

        // Documents written by other tools: ObjectId ids, no embedding asked for.
        let oid = ObjectId::parse_str("65a1b2c3d4e5f60718293a4b").unwrap();
        let mut other = doc! {"_id": oid, "text": "x", SCORE_FIELD: 0.5};
        let hit = settings.record_to_hit(other.clone(), false).unwrap();
        assert_eq!(hit.document.id.as_deref(), Some("65a1b2c3d4e5f60718293a4b"));
        assert!(hit.document.metadata.is_empty() && hit.vector.is_empty());
        other.remove("text");
        assert!(settings.record_to_hit(other, true).is_err(), "the embedding is missing");
    }

    #[test]
    fn checks_documents_before_writing() {
        let settings = Settings::default();
        let ids = settings
            .check_documents(&[Document::new("a").with_id("mine"), Document::new("b")])
            .unwrap();
        assert_eq!(ids[0], "mine");
        assert_eq!(ids[1].len(), 36);
        assert_eq!(&ids[1][14..15], "4");
        for bad in [
            Document::new("x").with_id(""),
            Document::new("x").with_metadata("_id", 1),
            Document::new("x").with_metadata("text", "clash"),
            Document::new("x").with_metadata("embedding", 1),
            Document::new("x").with_metadata(SCORE_FIELD, 1),
            Document::new("x").with_metadata("$where", 1),
            Document::new("x").with_metadata("a.b", 1),
            Document::new("x").with_metadata("big", u64::MAX),
        ] {
            assert!(settings.check_documents(std::slice::from_ref(&bad)).is_err(), "{bad:?}");
        }
        assert!(check_vectors(&[vec![1.0], vec![1.0, 2.0]], 2).is_err());
        assert!(check_vectors(&[vec![f32::NAN]], 1).is_err());
        assert!(check_vectors(&[vec![1.0]], 2).is_err());
    }

    #[test]
    fn index_definitions_name_the_vector_and_filter_fields() {
        let settings = Settings::default();
        let definition = settings.vector_index_definition(
            4,
            MongoSimilarity::DotProduct,
            &["lang", "meta.year"],
        );
        assert_eq!(
            definition.unwrap(),
            doc! {"fields": [
                {"type": "vector", "path": "embedding", "numDimensions": 4_i64, "similarity": "dotProduct"},
                {"type": "filter", "path": "lang"},
                {"type": "filter", "path": "meta.year"},
            ]}
        );
        assert!(settings.vector_index_definition(0, MongoSimilarity::Cosine, &[]).is_err());
        assert!(settings.vector_index_definition(4, MongoSimilarity::Cosine, &["$x"]).is_err());
    }

    #[test]
    fn errors_hide_the_connection_string() {
        let secrets = [SecretString::new("mongodb://u:pw-123@h"), SecretString::new("pw-123")];
        let error = mongodb::error::Error::custom("auth failed for mongodb://u:pw-123@h (pw-123)");
        let error = convert_error(error, &secrets);
        let text = format!("{error} {error:?}");
        assert!(!text.contains("pw-123"), "{text}");
        assert!(matches!(error, Error::Provider { retryable: false, .. }));
    }
}
