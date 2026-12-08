//! The vector store.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use redis::aio::ConnectionManager;
use redis::{Cmd, Value as Reply};
use serde_json::{Map, Value, json};

use crate::connection::{from_redis, open};
use crate::query::{Clause, RedisFilter, validate_field};

/// How many more hits to fetch when a closure filter will discard some.
const OVERFETCH: usize = 4;
/// Largest `k` asked of Redis (its default `MAXSEARCHRESULTS`).
const MAX_K: usize = 10_000;
/// Documents written per pipeline.
const BATCH: usize = 500;
/// Name of the distance in search replies.
const SCORE_FIELD: &str = "vector_score";

/// How documents are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StorageType {
    /// One hash per document (the default): text, metadata as JSON text,
    /// the vector as little-endian `f32` bytes, and each indexed metadata
    /// field as its own hash field.
    #[default]
    Hash,
    /// One JSON document per document, which needs the JSON module (part of
    /// Redis 8 and Redis Stack).
    Json,
}

/// How vectors are compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RedisDistance {
    /// Cosine (the default). Scores are `1 - distance`, the cosine similarity.
    #[default]
    Cosine,
    /// Squared Euclidean distance. Scores are `1 / (1 + distance)`.
    L2,
    /// Inner product; Redis reports `1 - dot`. Scores are `1 - distance`,
    /// the dot product.
    InnerProduct,
}

impl RedisDistance {
    fn name(self) -> &'static str {
        match self {
            Self::Cosine => "COSINE",
            Self::L2 => "L2",
            Self::InnerProduct => "IP",
        }
    }

    fn score(self, distance: f64) -> f32 {
        #[allow(clippy::cast_possible_truncation)]
        let score = match self {
            Self::Cosine | Self::InnerProduct => 1.0 - distance,
            Self::L2 => 1.0 / (1.0 + distance.max(0.0)),
        };
        score as f32
    }
}

/// The vector index algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VectorAlgorithm {
    /// Exact brute-force search (the default).
    #[default]
    Flat,
    /// HNSW graph: approximate and fast on large indexes.
    Hnsw {
        /// Connections per node (Redis default 16).
        m: u32,
        /// Candidate list size while building (Redis default 200).
        ef_construction: u32,
    },
}

/// A metadata field indexed for pre-filtering with [`RedisFilter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetadataField {
    /// Exact-match tags: strings, booleans (as `true` / `false`), numbers,
    /// or lists of strings. Values must not contain `,`, the separator.
    Tag(String),
    /// Numbers, for range filters.
    Numeric(String),
}

impl MetadataField {
    fn name(&self) -> &str {
        match self {
            Self::Tag(name) | Self::Numeric(name) => name,
        }
    }
}

/// Index layout of a [`RedisVectorStore`].
#[derive(Debug, Clone, PartialEq)]
pub struct RedisConfig {
    /// Index name.
    pub index_name: String,
    /// Prefix of document keys; key = prefix + id. Default `doc:{index}:`.
    pub key_prefix: String,
    /// Hash or JSON documents.
    pub storage: StorageType,
    /// Dimension of the vectors.
    pub dimension: usize,
    /// How vectors are compared.
    pub distance: RedisDistance,
    /// The vector index algorithm.
    pub algorithm: VectorAlgorithm,
    /// Metadata fields indexed for pre-filtering.
    pub metadata_fields: Vec<MetadataField>,
    /// Time to live of written documents; `None` keeps them.
    pub ttl: Option<Duration>,
    /// Field holding the text. Default `content`.
    pub content_key: String,
    /// Field holding the metadata. Default `metadata`.
    pub metadata_key: String,
    /// Field holding the vector. Default `content_vector`.
    pub vector_key: String,
}

impl RedisConfig {
    /// Hash documents with `dimension`-dimensional vectors, cosine distance
    /// and a flat index, under the prefix `doc:{index_name}:`.
    pub fn new(index_name: impl Into<String>, dimension: usize) -> Self {
        let index_name = index_name.into();
        Self {
            key_prefix: format!("doc:{index_name}:"),
            index_name,
            storage: StorageType::default(),
            dimension,
            distance: RedisDistance::default(),
            algorithm: VectorAlgorithm::default(),
            metadata_fields: Vec::new(),
            ttl: None,
            content_key: "content".into(),
            metadata_key: "metadata".into(),
            vector_key: "content_vector".into(),
        }
    }

    /// Sets the key prefix.
    #[must_use]
    pub fn with_key_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.key_prefix = prefix.into();
        self
    }

    /// Sets the storage type.
    #[must_use]
    pub fn with_storage(mut self, storage: StorageType) -> Self {
        self.storage = storage;
        self
    }

    /// Sets how vectors are compared.
    #[must_use]
    pub fn with_distance(mut self, distance: RedisDistance) -> Self {
        self.distance = distance;
        self
    }

    /// Sets the vector index algorithm.
    #[must_use]
    pub fn with_algorithm(mut self, algorithm: VectorAlgorithm) -> Self {
        self.algorithm = algorithm;
        self
    }

    /// Indexes a metadata field for pre-filtering.
    #[must_use]
    pub fn with_metadata_field(mut self, field: MetadataField) -> Self {
        self.metadata_fields.push(field);
        self
    }

    /// Expires written documents after `ttl` (rounded to milliseconds).
    #[must_use]
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
        self
    }

    fn validate(&self) -> Result<()> {
        let name_ok = (1..=256).contains(&self.index_name.len())
            && self
                .index_name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':' | b'.'));
        if !name_ok {
            return Err(Error::InvalidInput(
                "index names must be 1 to 256 ASCII letters, digits, `_`, `-`, `:` or `.`".into(),
            ));
        }
        if self.key_prefix.is_empty() || self.key_prefix.chars().any(char::is_whitespace) {
            return Err(Error::InvalidInput(
                "the key prefix must be non-empty without spaces".into(),
            ));
        }
        if !(1..=32_768).contains(&self.dimension) {
            return Err(Error::InvalidInput("the dimension must be between 1 and 32768".into()));
        }
        if let VectorAlgorithm::Hnsw { m, ef_construction } = self.algorithm
            && (m == 0 || ef_construction == 0)
        {
            return Err(Error::InvalidInput("HNSW needs m and ef_construction above 0".into()));
        }
        if self.ttl.is_some_and(|ttl| ttl.as_millis() == 0) {
            return Err(Error::InvalidInput("the time to live must be at least 1 ms".into()));
        }
        let mut names = vec![
            self.content_key.as_str(),
            self.metadata_key.as_str(),
            self.vector_key.as_str(),
            SCORE_FIELD,
        ];
        names.extend(self.metadata_fields.iter().map(MetadataField::name));
        for name in &names {
            validate_field(name)?;
        }
        if names.iter().enumerate().any(|(i, a)| names[i + 1..].contains(a)) {
            return Err(Error::InvalidInput(format!(
                "field names must differ from each other and from `{SCORE_FIELD}`"
            )));
        }
        Ok(())
    }

    /// The arguments of `FT.CREATE`.
    pub(crate) fn create_args(&self) -> Vec<String> {
        let json = self.storage == StorageType::Json;
        let mut args = vec![
            self.index_name.clone(),
            "ON".into(),
            if json { "JSON" } else { "HASH" }.into(),
            "PREFIX".into(),
            "1".into(),
            self.key_prefix.clone(),
            "SCHEMA".into(),
        ];
        let mut field = |path: String, alias: &str, kind: &[&str]| {
            if json {
                args.extend([path, "AS".into(), alias.to_owned()]);
            } else {
                args.push(alias.to_owned());
            }
            args.extend(kind.iter().map(|s| (*s).to_owned()));
        };
        field(format!("$.{}", self.content_key), &self.content_key, &["TEXT"]);
        let dimension = self.dimension.to_string();
        let mut vector = vec!["VECTOR"];
        let (m, ef);
        let common =
            ["TYPE", "FLOAT32", "DIM", &dimension, "DISTANCE_METRIC", self.distance.name()];
        match self.algorithm {
            VectorAlgorithm::Flat => {
                vector.extend(["FLAT", "6"]);
                vector.extend(common);
            }
            VectorAlgorithm::Hnsw { m: m_value, ef_construction } => {
                (m, ef) = (m_value.to_string(), ef_construction.to_string());
                vector.extend(["HNSW", "10"]);
                vector.extend(common);
                vector.extend(["M", &m, "EF_CONSTRUCTION", &ef]);
            }
        }
        field(format!("$.{}", self.vector_key), &self.vector_key, &vector);
        for metadata in &self.metadata_fields {
            let path = format!("$.{}.{}", self.metadata_key, metadata.name());
            match metadata {
                MetadataField::Tag(name) => field(path, name, &["TAG", "SEPARATOR", ","]),
                MetadataField::Numeric(name) => field(path, name, &["NUMERIC"]),
            }
        }
        args
    }

    fn check_filter(&self, filter: &RedisFilter) -> Result<()> {
        for clause in filter.clauses() {
            let (field, tag) = match clause {
                Clause::Tag { field, .. } => (field, true),
                Clause::Numeric { field, .. } => (field, false),
            };
            let declared = self.metadata_fields.iter().any(|f| match f {
                MetadataField::Tag(name) => tag && name == field,
                MetadataField::Numeric(name) => !tag && name == field,
            });
            if !declared {
                let kind = if tag { "Tag" } else { "Numeric" };
                return Err(Error::InvalidInput(format!(
                    "filter field {field:?} is not declared as MetadataField::{kind}"
                )));
            }
        }
        filter.to_query().map(drop)
    }
}

/// A [`VectorStore`] on a Redis search index.
///
/// Call [`create_index`](Self::create_index) once (it does nothing if the
/// index exists). Writes replace the whole document of an id; documents
/// without an id get a random UUID.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) adds a [`RedisFilter`] on indexed
/// metadata fields to every search, as a pre-filter of the KNN query. The
/// closure passed to [`VectorStore::similarity_search`] runs here: the store
/// fetches `k * 4` hits, applies it and keeps the best `k`, so a selective
/// closure can return fewer than `k`.
///
/// # Scores
///
/// Higher is closer: `1 - distance` for cosine and inner product, and
/// `1 / (1 + distance)` for L2.
///
/// The connection must use RESP2 (the default); connection URLs that ask for
/// RESP3 are refused.
#[derive(Clone)]
pub struct RedisVectorStore {
    connection: ConnectionManager,
    embeddings: Arc<dyn Embeddings>,
    config: Arc<RedisConfig>,
    filter: Option<String>,
    secrets: Arc<Vec<String>>,
}

impl RedisVectorStore {
    /// Connects to `url` (`redis://`, or `rediss://` for TLS; credentials as
    /// `redis://user:password@host:6379`), reconnecting automatically, with
    /// a 10 second connect timeout and a 60 second reply timeout. Errors
    /// never contain the URL or its password.
    pub async fn connect(
        url: &SecretString,
        embeddings: Arc<dyn Embeddings>,
        config: RedisConfig,
    ) -> Result<Self> {
        config.validate()?;
        let (connection, secrets) = open(url).await?;
        Ok(Self {
            connection,
            embeddings,
            config: Arc::new(config),
            filter: None,
            secrets: Arc::new(secrets),
        })
    }

    /// Creates a store on a connection set up elsewhere, for custom TLS,
    /// timeouts or credentials providers. It must use RESP2. Errors are not
    /// redacted beyond what the `redis` crate does.
    pub fn from_connection(
        connection: ConnectionManager,
        embeddings: Arc<dyn Embeddings>,
        config: RedisConfig,
    ) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            connection,
            embeddings,
            config: Arc::new(config),
            filter: None,
            secrets: Arc::default(),
        })
    }

    /// Adds this pre-filter to every search. Its fields must be declared in
    /// [`RedisConfig::metadata_fields`] with the matching kind.
    pub fn with_filter(mut self, filter: &RedisFilter) -> Result<Self> {
        self.config.check_filter(filter)?;
        self.filter = (!filter.is_empty()).then(|| filter.to_query()).transpose()?;
        Ok(self)
    }

    /// Adds this pre-filter, in Redis query syntax and sent as written, to
    /// every search, as Python's `filter` argument does: the KNN query
    /// becomes `({query})=>[KNN ...]`. Escape user text in it yourself.
    #[must_use]
    pub fn with_filter_query(mut self, query: impl Into<String>) -> Self {
        self.filter = Some(query.into());
        self
    }

    /// The index layout.
    pub fn config(&self) -> &RedisConfig {
        &self.config
    }

    async fn run<T: redis::FromRedisValue>(&self, command: &Cmd) -> Result<T> {
        let mut connection = self.connection.clone();
        command.query_async(&mut connection).await.map_err(|e| from_redis(&e, &self.secrets))
    }

    /// Creates the index unless one of that name exists.
    pub async fn create_index(&self) -> Result<()> {
        let mut command = redis::cmd("FT.CREATE");
        command.arg(self.config.create_args());
        match self.run::<()>(&command).await {
            Err(Error::Provider { message, .. }) if message.contains("already exists") => Ok(()),
            other => other,
        }
    }

    /// Drops the index, and with `delete_documents` every document in it.
    pub async fn drop_index(&self, delete_documents: bool) -> Result<()> {
        let mut command = redis::cmd("FT.DROPINDEX");
        command.arg(&self.config.index_name);
        if delete_documents {
            command.arg("DD");
        }
        self.run(&command).await
    }

    /// Stores documents with vectors computed elsewhere, returning their ids.
    pub async fn add_vectors(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        let ids = self.prepare(&documents)?;
        self.write(ids, documents, vectors).await
    }

    fn prepare(&self, documents: &[Document]) -> Result<Vec<String>> {
        documents
            .iter()
            .map(|document| {
                let id = document.id.clone().unwrap_or_else(fresh_id);
                if id.is_empty() {
                    return Err(Error::InvalidInput("document ids must not be empty".into()));
                }
                if self.config.storage == StorageType::Hash {
                    indexed_values(&self.config, &document.metadata)?;
                }
                Ok(id)
            })
            .collect()
    }

    async fn write(
        &self,
        ids: Vec<String>,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        if vectors.len() != documents.len() {
            return Err(Error::InvalidInput(format!(
                "got {} vectors for {} documents",
                vectors.len(),
                documents.len()
            )));
        }
        for vector in &vectors {
            check_vector(vector, self.config.dimension)?;
        }
        let c = &self.config;
        let ttl = c.ttl.map(|ttl| u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX));
        let rows: Vec<_> = ids.iter().zip(documents).zip(vectors).collect();
        for chunk in rows.chunks(BATCH) {
            let mut pipe = redis::pipe();
            pipe.atomic();
            for ((id, document), vector) in chunk {
                let key = format!("{}{id}", c.key_prefix);
                match c.storage {
                    StorageType::Hash => {
                        let metadata = serde_json::to_string(&document.metadata).map_err(|e| {
                            Error::InvalidInput(format!("metadata cannot be encoded: {e}"))
                        })?;
                        // DEL first so fields of an older version do not linger.
                        pipe.cmd("DEL").arg(&key).ignore();
                        let hset = pipe.cmd("HSET").arg(&key);
                        hset.arg(&c.content_key).arg(&document.page_content);
                        hset.arg(&c.metadata_key).arg(metadata);
                        hset.arg(&c.vector_key).arg(vector_bytes(vector));
                        for (field, value) in indexed_values(&self.config, &document.metadata)? {
                            hset.arg(field).arg(value);
                        }
                        hset.ignore();
                    }
                    StorageType::Json => {
                        let body = json!({
                            c.content_key.as_str(): document.page_content,
                            c.metadata_key.as_str(): document.metadata,
                            c.vector_key.as_str(): vector,
                        });
                        pipe.cmd("JSON.SET").arg(&key).arg("$").arg(body.to_string()).ignore();
                    }
                }
                if let Some(ms) = ttl {
                    pipe.cmd("PEXPIRE").arg(&key).arg(ms).ignore();
                }
            }
            let mut connection = self.connection.clone();
            pipe.query_async::<()>(&mut connection)
                .await
                .map_err(|e| from_redis(&e, &self.secrets))?;
        }
        Ok(ids)
    }

    /// Searches with a vector computed elsewhere.
    pub async fn search_by_vector(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let hits = self.search(vector, k, filter, false).await?;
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
        self.search(vector, k, filter, true).await
    }

    async fn search(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
        with_vectors: bool,
    ) -> Result<Vec<ScoredVector>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        check_vector(vector, self.config.dimension)?;
        let limit = if filter.is_some() { k.saturating_mul(OVERFETCH) } else { k }.min(MAX_K);
        let command =
            search_command(&self.config, self.filter.as_deref(), vector, limit, with_vectors);
        let reply: Reply = self.run(&command).await?;
        let mut hits = Vec::with_capacity(k);
        for hit in parse_search(&self.config, reply, with_vectors)? {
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
}

#[async_trait]
impl VectorStore for RedisVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let ids = self.prepare(&documents)?;
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.write(ids, documents, vectors).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        for chunk in ids.chunks(BATCH) {
            let keys: Vec<String> =
                chunk.iter().map(|id| format!("{}{id}", self.config.key_prefix)).collect();
            if keys.is_empty() {
                continue;
            }
            let mut command = redis::cmd("DEL");
            command.arg(keys);
            self.run::<i64>(&command).await?;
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

/// The hash fields of the indexed metadata of a document.
fn indexed_values(
    config: &RedisConfig,
    metadata: &Map<String, Value>,
) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    for field in &config.metadata_fields {
        let Some(value) = metadata.get(field.name()) else { continue };
        let bad = |why: &str| {
            Error::InvalidInput(format!(
                "metadata field {:?} cannot be indexed: {why}",
                field.name()
            ))
        };
        let text = match (field, value) {
            (_, Value::Null) => continue,
            (MetadataField::Numeric(_), Value::Number(n)) => n.to_string(),
            (MetadataField::Numeric(_), _) => return Err(bad("NUMERIC fields need numbers")),
            (MetadataField::Tag(_), Value::String(s)) => s.clone(),
            (MetadataField::Tag(_), Value::Bool(b)) => b.to_string(),
            (MetadataField::Tag(_), Value::Number(n)) => n.to_string(),
            (MetadataField::Tag(_), Value::Array(items)) => {
                let items: Option<Vec<&str>> = items.iter().map(Value::as_str).collect();
                items.ok_or_else(|| bad("TAG lists may only hold strings"))?.join(",")
            }
            (MetadataField::Tag(_), Value::Object(_)) => {
                return Err(bad("TAG fields cannot hold objects"));
            }
        };
        if matches!(field, MetadataField::Tag(_)) && !value.is_array() && text.contains(',') {
            return Err(bad("tags must not contain `,`, the separator"));
        }
        out.push((field.name().to_owned(), text));
    }
    Ok(out)
}

/// The KNN query string: the pre-filter, then the vector clause with the
/// query vector as the `$vector` parameter.
pub(crate) fn knn_query(config: &RedisConfig, prefilter: Option<&str>, k: usize) -> String {
    let prefilter = match prefilter {
        Some(filter) => format!("({filter})"),
        None => "*".into(),
    };
    format!("{prefilter}=>[KNN {k} @{} $vector AS {SCORE_FIELD}]", config.vector_key)
}

pub(crate) fn search_command(
    config: &RedisConfig,
    prefilter: Option<&str>,
    vector: &[f32],
    k: usize,
    with_vectors: bool,
) -> Cmd {
    let mut command = redis::cmd("FT.SEARCH");
    command.arg(&config.index_name).arg(knn_query(config, prefilter, k));
    command.arg("PARAMS").arg(2).arg("vector").arg(vector_bytes(vector));
    command.arg("SORTBY").arg(SCORE_FIELD).arg("ASC");
    let returned: Vec<&str> = match config.storage {
        StorageType::Json => vec!["$", SCORE_FIELD],
        StorageType::Hash if with_vectors => {
            vec![&config.content_key, &config.metadata_key, SCORE_FIELD, &config.vector_key]
        }
        StorageType::Hash => vec![&config.content_key, &config.metadata_key, SCORE_FIELD],
    };
    command.arg("RETURN").arg(returned.len()).arg(returned);
    command.arg("LIMIT").arg(0).arg(k).arg("DIALECT").arg(2);
    command
}

/// Reads a RESP2 `FT.SEARCH` reply: `[total, key, [field, value, ...], ...]`.
pub(crate) fn parse_search(
    config: &RedisConfig,
    reply: Reply,
    with_vectors: bool,
) -> Result<Vec<ScoredVector>> {
    let bad = |what: &str| Error::Parse(format!("unexpected FT.SEARCH reply: {what}"));
    let Reply::Array(items) = reply else { return Err(bad("not an array")) };
    let mut items = items.into_iter().skip(1);
    let mut hits = Vec::new();
    while let Some(key) = items.next() {
        let key = text(key).ok_or_else(|| bad("a key is not text"))?;
        let Some(Reply::Array(pairs)) = items.next() else { return Err(bad("missing fields")) };
        let mut fields: HashMap<String, Reply> = HashMap::new();
        let mut pairs = pairs.into_iter();
        while let (Some(name), Some(value)) = (pairs.next(), pairs.next()) {
            fields.insert(text(name).ok_or_else(|| bad("a field name is not text"))?, value);
        }
        let id = key.strip_prefix(&config.key_prefix).unwrap_or(&key).to_owned();
        let distance: f64 = fields
            .remove(SCORE_FIELD)
            .and_then(text)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| bad("missing score"))?;
        let (page_content, metadata, vector) = match config.storage {
            StorageType::Hash => {
                let content = fields.remove(&config.content_key).and_then(text).unwrap_or_default();
                let metadata = fields
                    .remove(&config.metadata_key)
                    .and_then(text)
                    .and_then(|s| serde_json::from_str::<Map<String, Value>>(&s).ok())
                    .unwrap_or_default();
                let vector = if with_vectors {
                    let bytes = match fields.remove(&config.vector_key) {
                        Some(Reply::BulkString(bytes)) => bytes,
                        _ => return Err(bad("missing vector")),
                    };
                    read_vector_bytes(&bytes, config.dimension).ok_or_else(|| bad("bad vector"))?
                } else {
                    Vec::new()
                };
                (content, metadata, vector)
            }
            StorageType::Json => {
                let body = fields.remove("$").and_then(text).ok_or_else(|| bad("missing $"))?;
                let mut body: Map<String, Value> =
                    serde_json::from_str(&body).map_err(|_| bad("document is not JSON"))?;
                let content = match body.remove(&config.content_key) {
                    Some(Value::String(s)) => s,
                    _ => String::new(),
                };
                let metadata = match body.remove(&config.metadata_key) {
                    Some(Value::Object(m)) => m,
                    _ => Map::new(),
                };
                let vector = if with_vectors {
                    let stored = body.remove(&config.vector_key).unwrap_or(Value::Null);
                    serde_json::from_value(stored).map_err(|_| bad("bad vector"))?
                } else {
                    Vec::new()
                };
                (content, metadata, vector)
            }
        };
        hits.push(ScoredVector {
            document: Document { id: Some(id), page_content, metadata },
            score: config.distance.score(distance),
            vector,
        });
    }
    Ok(hits)
}

fn text(reply: Reply) -> Option<String> {
    match reply {
        Reply::BulkString(bytes) => String::from_utf8(bytes).ok(),
        Reply::SimpleString(s) => Some(s),
        Reply::Int(n) => Some(n.to_string()),
        Reply::Double(x) => Some(x.to_string()),
        _ => None,
    }
}

pub(crate) fn vector_bytes(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_vector_bytes(bytes: &[u8], dimension: usize) -> Option<Vec<f32>> {
    let (chunks, rest) = bytes.as_chunks::<4>();
    (rest.is_empty() && chunks.len() == dimension)
        .then(|| chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

fn check_vector(vector: &[f32], dimension: usize) -> Result<()> {
    if vector.len() != dimension || !vector.iter().all(|x| x.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "expected a finite vector of {dimension} dimensions, got {} values",
            vector.len()
        )));
    }
    Ok(())
}

/// A random version 4 UUID.
fn fresh_id() -> String {
    let bits = fastrand::u128(..) & !(0xF << 76) & !(0x3 << 62) | (0x4 << 76) | (0x2 << 62);
    let hex = format!("{bits:032x}");
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn args(command: &Cmd) -> Vec<String> {
        command
            .args_iter()
            .map(|a| match a {
                redis::Arg::Simple(bytes) => String::from_utf8_lossy(bytes).into_owned(),
                _ => "<other>".into(),
            })
            .collect()
    }

    fn config() -> RedisConfig {
        RedisConfig::new("idx", 2)
            .with_metadata_field(MetadataField::Tag("lang".into()))
            .with_metadata_field(MetadataField::Numeric("year".into()))
    }

    #[test]
    fn builds_hash_and_json_schemas() {
        assert_eq!(
            config().create_args().join(" "),
            "idx ON HASH PREFIX 1 doc:idx: SCHEMA content TEXT content_vector VECTOR FLAT 6 \
             TYPE FLOAT32 DIM 2 DISTANCE_METRIC COSINE lang TAG SEPARATOR , year NUMERIC"
        );
        let json = config()
            .with_storage(StorageType::Json)
            .with_distance(RedisDistance::L2)
            .with_algorithm(VectorAlgorithm::Hnsw { m: 8, ef_construction: 100 });
        assert_eq!(
            json.create_args().join(" "),
            "idx ON JSON PREFIX 1 doc:idx: SCHEMA $.content AS content TEXT \
             $.content_vector AS content_vector VECTOR HNSW 10 TYPE FLOAT32 DIM 2 \
             DISTANCE_METRIC L2 M 8 EF_CONSTRUCTION 100 \
             $.metadata.lang AS lang TAG SEPARATOR , $.metadata.year AS year NUMERIC"
        );
    }

    #[test]
    fn validates_configs_and_filters() {
        assert!(config().validate().is_ok());
        assert!(RedisConfig::new("idx x", 2).validate().is_err());
        assert!(RedisConfig::new("idx", 0).validate().is_err());
        assert!(RedisConfig::new("idx", 2).with_key_prefix("").validate().is_err());
        assert!(RedisConfig::new("idx", 2).with_ttl(Duration::ZERO).validate().is_err());
        let clash =
            RedisConfig::new("idx", 2).with_metadata_field(MetadataField::Tag("content".into()));
        assert!(clash.validate().is_err());
        let score = RedisConfig::new("idx", 2)
            .with_metadata_field(MetadataField::Numeric(SCORE_FIELD.into()));
        assert!(score.validate().is_err());
        let bad = RedisConfig::new("idx", 2).with_metadata_field(MetadataField::Tag("a-b".into()));
        assert!(bad.validate().is_err());

        assert!(config().check_filter(&RedisFilter::new().tag("lang", "en")).is_ok());
        assert!(config().check_filter(&RedisFilter::new().tag("year", "x")).is_err());
        assert!(config().check_filter(&RedisFilter::new().range("lang", None, None)).is_err());
        assert!(config().check_filter(&RedisFilter::new().tag("other", "x")).is_err());
    }

    #[test]
    fn builds_knn_searches() {
        let filter = RedisFilter::new().tag("lang", "pt-BR").to_query().unwrap();
        let command = search_command(&config(), Some(&filter), &[1.0, 0.5], 4, true);
        let args = args(&command);
        assert_eq!(args[0], "FT.SEARCH");
        assert_eq!(args[1], "idx");
        assert_eq!(args[2], r"(@lang:{pt\-BR})=>[KNN 4 @content_vector $vector AS vector_score]");
        assert_eq!(args[3..6], ["PARAMS", "2", "vector"]);
        assert_eq!(
            command.args_iter().nth(6).map(|a| match a {
                redis::Arg::Simple(b) => b.to_vec(),
                _ => Vec::new(),
            }),
            Some(vector_bytes(&[1.0, 0.5]))
        );
        assert_eq!(
            args[7..].join(" "),
            "SORTBY vector_score ASC RETURN 4 content metadata vector_score content_vector \
             LIMIT 0 4 DIALECT 2"
        );
        assert_eq!(
            knn_query(&config(), None, 3),
            "*=>[KNN 3 @content_vector $vector AS vector_score]"
        );
        let json = config().with_storage(StorageType::Json);
        assert!(args_of_json(&json).contains("RETURN 2 $ vector_score"));
    }

    fn args_of_json(config: &RedisConfig) -> String {
        args(&search_command(config, None, &[0.0, 1.0], 2, false)).join(" ")
    }

    fn bulk(text: &str) -> Reply {
        Reply::BulkString(text.as_bytes().to_vec())
    }

    #[test]
    fn parses_hash_and_json_replies() {
        let reply = Reply::Array(vec![
            Reply::Int(2),
            bulk("doc:idx:a"),
            Reply::Array(vec![
                bulk("content"),
                bulk("alpha"),
                bulk("metadata"),
                bulk(r#"{"lang":"en"}"#),
                bulk("vector_score"),
                bulk("0.25"),
                bulk("content_vector"),
                Reply::BulkString(vector_bytes(&[1.0, 0.0])),
            ]),
            bulk("doc:idx:b"),
            Reply::Array(vec![
                bulk("vector_score"),
                bulk("1"),
                bulk("content"),
                bulk("beta"),
                bulk("content_vector"),
                Reply::BulkString(vector_bytes(&[0.0, 1.0])),
            ]),
        ]);
        let hits = parse_search(&config(), reply, true).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(
            hits[0].document,
            Document::new("alpha").with_id("a").with_metadata("lang", "en")
        );
        assert_eq!(hits[0].score, 0.75);
        assert_eq!(hits[0].vector, [1.0, 0.0]);
        assert_eq!(hits[1].document.id.as_deref(), Some("b"));
        assert!(hits[1].document.metadata.is_empty());

        let json = config().with_storage(StorageType::Json).with_distance(RedisDistance::L2);
        let body = r#"{"content":"x","metadata":{"year":2020},"content_vector":[0.5,0.5]}"#;
        let reply = Reply::Array(vec![
            Reply::Int(1),
            bulk("doc:idx:j"),
            Reply::Array(vec![bulk("$"), bulk(body), bulk("vector_score"), bulk("1")]),
        ]);
        let hits = parse_search(&json, reply, true).unwrap();
        assert_eq!(hits[0].document.metadata["year"], 2020);
        assert_eq!(hits[0].vector, [0.5, 0.5]);
        assert_eq!(hits[0].score, 0.5);

        assert!(parse_search(&config(), Reply::Int(0), false).is_err());
        let short = Reply::Array(vec![Reply::Int(1), bulk("doc:idx:a")]);
        assert!(parse_search(&config(), short, false).is_err());
        let bad_vector = Reply::Array(vec![
            Reply::Int(1),
            bulk("doc:idx:a"),
            Reply::Array(vec![
                bulk("vector_score"),
                bulk("0"),
                bulk("content_vector"),
                bulk("abc"),
            ]),
        ]);
        assert!(parse_search(&config(), bad_vector, true).is_err());
    }

    #[test]
    fn indexes_metadata_into_hash_fields() {
        let mut store_config = config();
        store_config.metadata_fields.push(MetadataField::Tag("tags".into()));
        let values = |metadata: Value| -> Result<Vec<(String, String)>> {
            indexed_values(&store_config, metadata.as_object().unwrap())
        };
        assert_eq!(
            values(json!({"lang": "en", "year": 2020, "tags": ["a", "b"], "other": {"x": 1}}))
                .unwrap(),
            [
                ("lang".into(), "en".into()),
                ("year".into(), "2020".into()),
                ("tags".into(), "a,b".into())
            ]
        );
        assert!(values(json!({"year": "2020"})).is_err());
        assert!(values(json!({"lang": "a,b"})).is_err());
        assert!(values(json!({"tags": [1]})).is_err());
        assert!(values(json!({"lang": {"x": 1}})).is_err());
        assert_eq!(
            values(json!({"lang": true, "year": null})).unwrap(),
            [("lang".into(), "true".into())]
        );
    }

    #[test]
    fn redacts_urls_and_passwords() {
        use crate::connection::{redact_text, secrets_of};
        let secrets = secrets_of("rediss://user:p%40ss@cache.example:6380/0");
        let text =
            redact_text("failed rediss://user:p%40ss@cache.example:6380/0 p@ss p%40ss", &secrets);
        assert!(!text.contains("ss"), "{text}");
        let secrets = secrets_of("redis://token123@host");
        assert!(!redact_text("bad token123", &secrets).contains("token123"));
    }

    #[tokio::test]
    async fn connection_errors_do_not_echo_secrets() {
        let embeddings = Arc::new(langchain_core::testing::HashEmbeddings::new(2));
        let config = RedisConfig::new("idx", 2);
        for url in [
            "redis://:hunter2@[::1",
            "rediss://:hunter2@127.0.0.1:1/0",
            "redis://:hunter2@127.0.0.1:1/0?protocol=resp3",
        ] {
            let result =
                RedisVectorStore::connect(&url.into(), embeddings.clone(), config.clone()).await;
            let error = result.err().unwrap();
            let text = format!("{error} {error:?}");
            assert!(!text.contains("hunter2"), "{text}");
        }
    }

    #[test]
    fn vectors_round_trip_and_scores_grow_with_similarity() {
        let bytes = vector_bytes(&[1.5, -2.0]);
        assert_eq!(read_vector_bytes(&bytes, 2).unwrap(), [1.5, -2.0]);
        assert!(read_vector_bytes(&bytes, 3).is_none());
        assert!(read_vector_bytes(&bytes[..7], 2).is_none());
        assert!(check_vector(&[1.0], 2).is_err());
        assert!(check_vector(&[1.0, f32::INFINITY], 2).is_err());
        assert_eq!(RedisDistance::InnerProduct.score(-1.0), 2.0);
        assert!(RedisDistance::L2.score(0.0) > RedisDistance::L2.score(4.0));
        assert_eq!(fresh_id().len(), 36);
    }
}
