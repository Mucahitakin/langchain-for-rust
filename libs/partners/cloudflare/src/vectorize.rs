//! Vectorize vector store, like Python's `CloudflareVectorize`.
//!
//! Vectors and metadata live in a Vectorize index (REST API v2,
//! `/accounts/{account_id}/vectorize/v2/indexes/{index}/...`); the texts live
//! in a D1 table named after the index, with the columns `id` (primary key),
//! `text`, `namespace` and `metadata` (JSON text), as in Python. Without a
//! D1 database the texts are not stored and documents come back with empty
//! `page_content`, as in Python.
//!
//! - Writes send newline-delimited JSON (`application/x-ndjson`) to `insert`
//!   (the default, which fails for existing ids) or `upsert`, at most 5000
//!   vectors per call. Vectorize applies writes asynchronously; with `wait`
//!   the store polls the index `info` until `processedUpToMutation` reaches
//!   the write's mutation id.
//! - Searches send `{"vector", "topK", "namespace"?, "filter"?,
//!   "returnMetadata", "returnValues"?}` to `query`. Returned metadata
//!   becomes the document metadata, with `_namespace` and `_values` when
//!   returned.
//! - Server-side metadata filters use Vectorize's filter syntax
//!   ([`SearchOptions::filter`]); filtering on a property needs a metadata
//!   index ([`create_metadata_index`](CloudflareVectorize::create_metadata_index)).
//!
//! # Difference from Python
//!
//! Python asks for 20 matches whenever all metadata or the values are
//! returned, whatever `k` is (Vectorize allows at most 20 then). Here `topK`
//! is `k` capped at 20 in that case (and at 100 otherwise), so at most `k`
//! documents come back.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value, json};

use crate::common::{
    account_from_env, check_account_id, check_segment, env, envelope_result, py_json, uuid4,
};
use crate::d1::D1Database;
use crate::{
    API_BASE_URL, API_TOKEN_VARIABLE, D1_API_TOKEN_VARIABLE, D1_DATABASE_ID_VARIABLE,
    VECTORIZE_API_TOKEN_VARIABLE,
};

const PROVIDER: &str = "cloudflare-vectorize";
/// Most vectors one write takes.
const MAX_INSERT_SIZE: usize = 5000;
const DEFAULT_TOP_K: usize = 20;
const MAX_TOP_K: usize = 100;
const DEFAULT_WAIT: Duration = Duration::from_secs(5);
const DEFAULT_MAX_WAIT: Duration = Duration::from_secs(300);
/// D1 binds at most 100 parameters per statement.
const D1_MAX_PARAMS: usize = 100;
const POLL_ERROR_LIMIT: u32 = 5;

/// API tokens: a global one, or tokens scoped to Vectorize and D1 (which
/// win over the global one).
#[derive(Clone, Default)]
pub struct VectorizeCredentials {
    /// A token for all services (`CF_API_TOKEN`).
    pub api_token: Option<SecretString>,
    /// A token for Vectorize (`CF_VECTORIZE_API_TOKEN`).
    pub vectorize_api_token: Option<SecretString>,
    /// A token for D1 (`CF_D1_API_TOKEN`).
    pub d1_api_token: Option<SecretString>,
}

impl fmt::Debug for VectorizeCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VectorizeCredentials")
            .field("api_token", &self.api_token.is_some())
            .field("vectorize_api_token", &self.vectorize_api_token.is_some())
            .field("d1_api_token", &self.d1_api_token.is_some())
            .finish()
    }
}

impl VectorizeCredentials {
    /// One token for Vectorize and D1.
    pub fn global(api_token: SecretString) -> Self {
        Self { api_token: Some(api_token), ..Self::default() }
    }

    /// Reads `CF_API_TOKEN`, `CF_VECTORIZE_API_TOKEN` and `CF_D1_API_TOKEN`.
    pub fn from_env() -> Self {
        let read = |name: &str| env(name).map(SecretString::new);
        Self {
            api_token: read(API_TOKEN_VARIABLE),
            vectorize_api_token: read(VECTORIZE_API_TOKEN_VARIABLE),
            d1_api_token: read(D1_API_TOKEN_VARIABLE),
        }
    }
}

fn non_empty(token: Option<&SecretString>) -> Option<&SecretString> {
    token.filter(|t| !t.expose().trim().is_empty())
}

/// What metadata a search returns (`returnMetadata`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReturnMetadata {
    /// No metadata.
    None,
    /// Only indexed metadata properties.
    Indexed,
    /// All metadata (the default).
    #[default]
    All,
}

impl ReturnMetadata {
    fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Indexed => "indexed",
            Self::All => "all",
        }
    }
}

/// Settings of a search.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchOptions {
    /// What metadata comes back (all by default).
    pub return_metadata: ReturnMetadata,
    /// Whether vector values come back, in the metadata as `_values`.
    pub return_values: bool,
    /// Whether texts are read from D1 (yes by default, when configured).
    pub include_d1: bool,
    /// The index, instead of the store's.
    pub index_name: Option<String>,
    /// A Vectorize metadata filter, such as `{"genre": {"$eq": "drama"}}`.
    pub filter: Option<Value>,
    /// Searches only this namespace.
    pub namespace: Option<String>,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            return_metadata: ReturnMetadata::All,
            return_values: false,
            include_d1: true,
            index_name: None,
            filter: None,
            namespace: None,
        }
    }
}

/// Settings of a write.
#[derive(Debug, Clone, PartialEq)]
pub struct AddOptions {
    /// Ids of the texts; random UUIDs when absent.
    pub ids: Option<Vec<String>>,
    /// Namespace of each text.
    pub namespaces: Option<Vec<String>>,
    /// Uses `upsert` instead of `insert` (which fails for existing ids).
    pub upsert: bool,
    /// The index, instead of the store's.
    pub index_name: Option<String>,
    /// Whether texts are written to D1 (yes by default, when configured).
    pub include_d1: bool,
    /// Waits until Vectorize has applied the write.
    pub wait: bool,
}

impl Default for AddOptions {
    fn default() -> Self {
        Self {
            ids: None,
            namespaces: None,
            upsert: false,
            index_name: None,
            include_d1: true,
            wait: false,
        }
    }
}

/// Settings of a deletion.
#[derive(Debug, Clone, PartialEq)]
pub struct DeleteOptions {
    /// The index, instead of the store's.
    pub index_name: Option<String>,
    /// Whether rows are deleted from D1 too (yes by default).
    pub include_d1: bool,
    /// Waits until Vectorize has applied the deletion.
    pub wait: bool,
}

impl Default for DeleteOptions {
    fn default() -> Self {
        Self { index_name: None, include_d1: true, wait: false }
    }
}

/// Settings of a new index.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexConfig {
    /// Vector length (1024 by default).
    pub dimensions: u32,
    /// `cosine` (the default), `euclidean` or `dot-product`.
    pub metric: String,
    /// A description.
    pub description: Option<String>,
    /// Whether the D1 table is created (dropped, on deletion) too.
    pub include_d1: bool,
    /// Waits until the index is ready.
    pub wait: bool,
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            dimensions: 1024,
            metric: "cosine".into(),
            description: None,
            include_d1: true,
            wait: false,
        }
    }
}

/// A Vectorize index with its texts in D1.
///
/// ```no_run
/// # async fn demo(embeddings: std::sync::Arc<dyn langchain_core::Embeddings>) -> langchain_core::Result<()> {
/// use langchain_cloudflare::{CloudflareVectorize, VectorizeCredentials};
/// use langchain_core::{Document, VectorStore};
///
/// let store = CloudflareVectorize::new(
///     embeddings,
///     "my-account-id",
///     VectorizeCredentials::global("token".into()),
///     Some("my-d1-database-id"),
/// )?
/// .with_index_name("my-index")?;
/// store.add_documents(vec![Document::new("hello")]).await?;
/// let hits = store.similarity_search("hi", 4, None).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct CloudflareVectorize {
    http: HttpClient,
    account_id: String,
    embeddings: Arc<dyn Embeddings>,
    d1: Option<D1Database>,
    index_name: Option<String>,
    wait_interval: Duration,
    max_wait: Duration,
}

impl fmt::Debug for CloudflareVectorize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudflareVectorize")
            .field("account_id", &self.account_id)
            .field("index_name", &self.index_name)
            .field("d1", &self.d1)
            .finish_non_exhaustive()
    }
}

/// One vector with its text, as Python's `VectorizeRecord`.
struct Record {
    id: String,
    text: String,
    values: Vec<f32>,
    namespace: Option<String>,
    metadata: Map<String, Value>,
}

fn table_name(name: &str) -> Result<String> {
    if name.is_empty() {
        return Err(Error::InvalidInput("table_name must be provided".into()));
    }
    check_segment("table name", name)?;
    Ok(format!("\"{name}\""))
}

impl CloudflareVectorize {
    /// A store of the account `account_id`; texts go to the D1 database
    /// `d1_database_id` when given.
    pub fn new(
        embeddings: Arc<dyn Embeddings>,
        account_id: &str,
        credentials: VectorizeCredentials,
        d1_database_id: Option<&str>,
    ) -> Result<Self> {
        Self::with_config(
            embeddings,
            account_id,
            credentials,
            d1_database_id,
            HttpConfig::new(API_BASE_URL),
        )
    }

    /// Reads `CF_ACCOUNT_ID`, the tokens (see
    /// [`VectorizeCredentials::from_env`]) and `CF_D1_DATABASE_ID`.
    pub fn from_env(embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let database = env(D1_DATABASE_ID_VARIABLE);
        Self::new(
            embeddings,
            &account_from_env()?,
            VectorizeCredentials::from_env(),
            database.as_deref(),
        )
    }

    /// Uses another API root (`config.base_url`) or other limits, for
    /// Vectorize and D1.
    pub fn with_config(
        embeddings: Arc<dyn Embeddings>,
        account_id: &str,
        credentials: VectorizeCredentials,
        d1_database_id: Option<&str>,
        config: HttpConfig,
    ) -> Result<Self> {
        let account_id = check_account_id(account_id)?;
        let global = non_empty(credentials.api_token.as_ref());
        let vectorize_token =
            non_empty(credentials.vectorize_api_token.as_ref()).or(global).ok_or_else(|| {
                Error::Config(
                    "a Cloudflare API token (CF_API_TOKEN) or a Vectorize token \
                     (CF_VECTORIZE_API_TOKEN) must be given"
                        .into(),
                )
            })?;
        let database = d1_database_id.map(str::trim).filter(|d| !d.is_empty());
        let d1 = match database {
            Some(database) => {
                let token =
                    non_empty(credentials.d1_api_token.as_ref()).or(global).ok_or_else(|| {
                        Error::Config(
                            "a D1 database needs a global API token (CF_API_TOKEN) or a D1 token \
                         (CF_D1_API_TOKEN)"
                                .into(),
                        )
                    })?;
                Some(D1Database::with_config(&account_id, database, token, config.clone())?)
            }
            None => None,
        };
        let http = HttpClient::new(PROVIDER, config)?.with_secret(
            "authorization",
            "Bearer ",
            &SecretString::new(vectorize_token.expose().trim()),
        )?;
        Ok(Self {
            http,
            account_id,
            embeddings,
            d1,
            index_name: None,
            wait_interval: DEFAULT_WAIT,
            max_wait: DEFAULT_MAX_WAIT,
        })
    }

    /// The index used when an operation names none.
    pub fn with_index_name(mut self, index_name: &str) -> Result<Self> {
        self.index_name = Some(check_segment("index name", index_name)?);
        Ok(self)
    }

    /// Time between checks while waiting for a write (5 seconds by
    /// default; Python's `default_wait_seconds`).
    #[must_use]
    pub fn with_wait_interval(mut self, interval: Duration) -> Self {
        self.wait_interval = interval;
        self
    }

    /// Longest wait for a write (5 minutes by default).
    #[must_use]
    pub fn with_max_wait(mut self, max_wait: Duration) -> Self {
        self.max_wait = max_wait;
        self
    }

    /// The embeddings of the store.
    pub fn embeddings(&self) -> &Arc<dyn Embeddings> {
        &self.embeddings
    }

    fn index<'a>(&'a self, index_name: Option<&'a str>) -> Result<String> {
        let name = index_name
            .or(self.index_name.as_deref())
            .ok_or_else(|| Error::InvalidInput("index_name must be provided".into()))?;
        check_segment("index name", name)
    }

    fn indexes_path(&self) -> String {
        format!("/accounts/{}/vectorize/v2/indexes", self.account_id)
    }

    fn path(&self, index: &str, endpoint: &str) -> String {
        format!("{}/{index}/{endpoint}", self.indexes_path())
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let reply: Value = self.http.post_json(path, body).await?;
        envelope_result(PROVIDER, reply)
    }

    async fn get(&self, path: &str) -> Result<Value> {
        let reply: Value = self.http.get_json(path).await?;
        envelope_result(PROVIDER, reply)
    }

    // MARK: writes

    /// Embeds and writes `texts`, returning their ids, like Python's
    /// `add_texts`. Metadata keys `_namespace` and `_values` are dropped.
    pub async fn add_texts(
        &self,
        texts: &[String],
        metadatas: Option<&[Map<String, Value>]>,
        options: &AddOptions,
    ) -> Result<Vec<String>> {
        let index = self.index(options.index_name.as_deref())?;
        if texts.len() > MAX_INSERT_SIZE {
            return Err(Error::InvalidInput(format!(
                "Number of texts ({}) exceeds maximum allowed ({MAX_INSERT_SIZE})",
                texts.len()
            )));
        }
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let vectors = self.embeddings.embed_documents(texts).await?;
        if vectors.len() != texts.len() {
            return Err(Error::Parse(format!(
                "the embeddings returned {} vectors for {} texts",
                vectors.len(),
                texts.len()
            )));
        }
        let ids = match &options.ids {
            Some(ids) if ids.len() != texts.len() => {
                return Err(Error::InvalidInput(format!(
                    "{} ids were given for {} texts",
                    ids.len(),
                    texts.len()
                )));
            }
            Some(ids) => ids.clone(),
            None => texts.iter().map(|_| uuid4()).collect(),
        };
        let records: Vec<Record> = texts
            .iter()
            .zip(vectors)
            .zip(&ids)
            .enumerate()
            .map(|(i, ((text, values), id))| {
                let mut metadata = metadatas.and_then(|m| m.get(i)).cloned().unwrap_or_default();
                metadata.remove("_namespace");
                metadata.remove("_values");
                Record {
                    id: id.clone(),
                    text: text.clone(),
                    values,
                    namespace: options.namespaces.as_ref().and_then(|n| n.get(i)).cloned(),
                    metadata,
                }
            })
            .collect();
        let mut ndjson = Vec::new();
        for record in &records {
            let line = json!({
                "id": record.id,
                "values": record.values,
                "namespace": record.namespace,
                "metadata": record.metadata,
            });
            serde_json::to_writer(&mut ndjson, &line)
                .map_err(|e| Error::InvalidInput(format!("vector cannot be encoded: {e}")))?;
            ndjson.push(b'\n');
        }
        ndjson.pop();
        let endpoint = if options.upsert { "upsert" } else { "insert" };
        let reply: Value = self
            .http
            .post_bytes(&self.path(&index, endpoint), "application/x-ndjson", ndjson)
            .await?;
        let result = envelope_result(PROVIDER, reply)?;
        if options.include_d1 && self.d1.is_some() {
            self.d1_create_table(&index).await?;
            self.d1_upsert_texts(&index, &records, options.upsert).await?;
        }
        if options.wait
            && let Some(mutation) = result.get("mutationId").and_then(Value::as_str)
        {
            self.poll_mutation(&index, Some(mutation)).await?;
        }
        Ok(ids)
    }

    /// Deletes vectors (and their D1 rows) by id, like Python's `delete`.
    pub async fn delete_with(&self, ids: &[String], options: &DeleteOptions) -> Result<()> {
        let index = self.index(options.index_name.as_deref())?;
        let result = self.post(&self.path(&index, "delete_by_ids"), &json!({"ids": ids})).await?;
        if options.include_d1 && self.d1.is_some() {
            self.d1_delete(&index, ids).await?;
        }
        if options.wait
            && let Some(mutation) = result.get("mutationId").and_then(Value::as_str)
        {
            self.poll_mutation(&index, Some(mutation)).await?;
        }
        Ok(())
    }

    // MARK: reads

    /// Searches with a query text, returning documents and scores, like
    /// Python's `similarity_search_with_score`.
    pub async fn similarity_search_with_options(
        &self,
        query: &str,
        k: usize,
        options: &SearchOptions,
    ) -> Result<Vec<ScoredDocument>> {
        let vector = self.embeddings.embed_query(query).await?;
        let hits = self.search_by_vector(&vector, k, options).await?;
        Ok(hits
            .into_iter()
            .map(|(document, score, _)| ScoredDocument { document, score })
            .collect())
    }

    /// Searches with a vector, returning documents, scores and (when
    /// requested) the stored vectors.
    pub async fn search_by_vector(
        &self,
        vector: &[f32],
        k: usize,
        options: &SearchOptions,
    ) -> Result<Vec<(Document, f32, Option<Vec<f32>>)>> {
        let index = self.index(options.index_name.as_deref())?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let cap = if options.return_metadata == ReturnMetadata::All || options.return_values {
            DEFAULT_TOP_K
        } else {
            MAX_TOP_K
        };
        let mut body = Map::new();
        body.insert("vector".into(), json!(vector));
        body.insert("topK".into(), json!(k.min(cap)));
        if let Some(namespace) = options.namespace.as_ref().filter(|n| !n.is_empty()) {
            body.insert("namespace".into(), json!(namespace));
        }
        if let Some(filter) =
            options.filter.as_ref().filter(|f| f.as_object().is_none_or(|o| !o.is_empty()))
        {
            body.insert("filter".into(), filter.clone());
        }
        body.insert("returnMetadata".into(), json!(options.return_metadata.as_str()));
        if options.return_values {
            body.insert("returnValues".into(), json!(true));
        }
        let result = self.post(&self.path(&index, "query"), &Value::Object(body)).await?;
        let matches = match result.get("matches") {
            Some(Value::Array(matches)) => matches.clone(),
            _ => Vec::new(),
        };
        let rows = if options.include_d1 && self.d1.is_some() {
            let ids: Vec<String> = matches
                .iter()
                .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_owned))
                .collect();
            self.d1_get_by_ids(&index, &ids).await?
        } else {
            Vec::new()
        };
        let documents = combine(&matches, &rows);
        Ok(matches
            .iter()
            .zip(documents)
            .map(|(hit, document)| {
                #[allow(clippy::cast_possible_truncation)]
                let score = hit.get("score").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                let values = hit
                    .get("values")
                    .and_then(|v| serde_json::from_value::<Vec<f32>>(v.clone()).ok());
                (document, score, values)
            })
            .collect())
    }

    /// The documents with these ids, from the store's index, like Python's
    /// `get_by_ids`.
    pub async fn get_by_ids(&self, ids: &[String]) -> Result<Vec<Document>> {
        let index = self.index(None)?;
        let result = self.post(&self.path(&index, "get_by_ids"), &json!({"ids": ids})).await?;
        let vectors = match result {
            Value::Array(vectors) => vectors,
            _ => Vec::new(),
        };
        let rows =
            if self.d1.is_some() { self.d1_get_by_ids(&index, ids).await? } else { Vec::new() };
        Ok(combine(&vectors, &rows))
    }

    // MARK: indexes

    /// The index's `info`: `dimensions`, `vectorCount`,
    /// `processedUpToMutation` and `processedUpToDatetime`.
    pub async fn get_index_info(&self, index_name: Option<&str>) -> Result<Value> {
        let index = self.index(index_name)?;
        self.get(&self.path(&index, "info")).await
    }

    /// The index's description (`GET /indexes/{name}`).
    pub async fn get_index(&self, index_name: Option<&str>) -> Result<Value> {
        let index = self.index(index_name)?;
        self.get(&format!("{}/{index}", self.indexes_path())).await
    }

    /// All indexes of the account.
    pub async fn list_indexes(&self) -> Result<Vec<Value>> {
        match self.get(&self.indexes_path()).await? {
            Value::Array(indexes) => Ok(indexes),
            _ => Ok(Vec::new()),
        }
    }

    /// Creates an index (and its D1 table), like Python's `create_index`;
    /// fails when it exists.
    pub async fn create_index(
        &self,
        index_name: Option<&str>,
        config: &IndexConfig,
    ) -> Result<Value> {
        let index = self.index(index_name)?;
        match self.get_index(Some(&index)).await {
            Ok(_) => return Err(Error::InvalidInput(format!("Index {index} already exists"))),
            Err(Error::Provider { status: Some(404 | 410), .. }) => {}
            Err(other) => return Err(other),
        }
        let mut body = json!({
            "name": index,
            "config": {"dimensions": config.dimensions, "metric": config.metric},
        });
        if let (Some(description), Some(object)) = (&config.description, body.as_object_mut()) {
            object.insert("description".into(), json!(description));
        }
        let result = self.post(&self.indexes_path(), &body).await?;
        if config.include_d1 && self.d1.is_some() {
            self.d1_create_table(&index).await?;
        }
        if config.wait {
            self.poll_mutation(&index, None).await?;
        }
        Ok(result)
    }

    /// Deletes an index (and drops its D1 table unless `include_d1` is
    /// off).
    pub async fn delete_index(&self, index_name: Option<&str>, include_d1: bool) -> Result<Value> {
        let index = self.index(index_name)?;
        let reply: Value =
            self.http.delete_json(&format!("{}/{index}", self.indexes_path())).await?;
        let result = envelope_result(PROVIDER, reply)?;
        if include_d1 && self.d1.is_some() {
            self.d1_drop_table(&index).await?;
        }
        Ok(result)
    }

    /// Indexes the metadata property `property_name` (`index_type`:
    /// `string`, `number` or `boolean`) so filters can use it.
    pub async fn create_metadata_index(
        &self,
        property_name: &str,
        index_type: &str,
        index_name: Option<&str>,
        wait: bool,
    ) -> Result<Value> {
        let index = self.index(index_name)?;
        let result = self
            .post(
                &self.path(&index, "metadata_index/create"),
                &json!({"propertyName": property_name, "indexType": index_type}),
            )
            .await?;
        if wait && let Some(mutation) = result.get("mutationId").and_then(Value::as_str) {
            self.poll_mutation(&index, Some(mutation)).await?;
        }
        Ok(result)
    }

    /// The metadata indexes of an index.
    pub async fn list_metadata_indexes(&self, index_name: Option<&str>) -> Result<Vec<Value>> {
        let index = self.index(index_name)?;
        let result = self.get(&self.path(&index, "metadata_index/list")).await?;
        match result.get("metadataIndexes") {
            Some(Value::Array(indexes)) => Ok(indexes.clone()),
            _ => Ok(Vec::new()),
        }
    }

    /// Removes the metadata index of `property_name`.
    pub async fn delete_metadata_index(
        &self,
        property_name: &str,
        index_name: Option<&str>,
    ) -> Result<Value> {
        let index = self.index(index_name)?;
        self.post(
            &self.path(&index, "metadata_index/delete"),
            &json!({"propertyName": property_name}),
        )
        .await
    }

    /// Creates the index and adds `texts`, like Python's `from_texts`.
    pub async fn from_texts(
        self,
        texts: &[String],
        metadatas: Option<&[Map<String, Value>]>,
        index: &IndexConfig,
        options: &AddOptions,
    ) -> Result<Self> {
        self.create_index(options.index_name.as_deref(), index).await?;
        self.add_texts(texts, metadatas, options).await?;
        Ok(self)
    }

    /// Python's `_poll_mutation_status`.
    async fn poll_mutation(&self, index: &str, mutation: Option<&str>) -> Result<()> {
        let deadline = Instant::now() + self.max_wait;
        tokio::time::sleep(self.wait_interval).await;
        let mut errors = 0u32;
        loop {
            if Instant::now() > deadline {
                return Err(Error::Timeout(self.max_wait));
            }
            let info = match self.get_index_info(Some(index)).await {
                Ok(info) => {
                    errors = 0;
                    info
                }
                Err(error) => {
                    if errors >= POLL_ERROR_LIMIT {
                        return Err(error);
                    }
                    errors += 1;
                    tokio::time::sleep(Duration::from_secs(2u64.pow(errors))).await;
                    continue;
                }
            };
            let done = match mutation {
                Some(mutation) => {
                    info.get("processedUpToMutation").and_then(Value::as_str) == Some(mutation)
                }
                None => info.get("dimensions").is_some_and(|d| !d.is_null()),
            };
            if done {
                return Ok(());
            }
            tokio::time::sleep(self.wait_interval).await;
        }
    }

    // MARK: D1

    fn d1(&self) -> Result<&D1Database> {
        self.d1.as_ref().ok_or_else(|| Error::Config("D1 database ID is required".into()))
    }

    /// Creates the text table `table_name` unless it exists.
    pub async fn d1_create_table(&self, table_name: &str) -> Result<()> {
        let table = table_name_of(table_name)?;
        self.d1()?
            .query(
                &format!(
                    "CREATE TABLE IF NOT EXISTS {table} (id TEXT NOT NULL, text TEXT, namespace \
                     TEXT, metadata TEXT, PRIMARY KEY (id))"
                ),
                &[],
            )
            .await?;
        Ok(())
    }

    /// Drops the text table `table_name` if it exists.
    pub async fn d1_drop_table(&self, table_name: &str) -> Result<()> {
        let table = table_name_of(table_name)?;
        self.d1()?.query(&format!("DROP TABLE IF EXISTS {table}"), &[]).await?;
        Ok(())
    }

    async fn d1_upsert_texts(
        &self,
        table_name: &str,
        records: &[Record],
        upsert: bool,
    ) -> Result<()> {
        let table = table_name_of(table_name)?;
        let d1 = self.d1()?;
        for batch in records.chunks(D1_MAX_PARAMS / 4) {
            let placeholders = vec!["(?, ?, ?, ?)"; batch.len()].join(", ");
            let mut sql = format!(
                "INSERT INTO {table} (id, text, namespace, metadata) VALUES {placeholders}"
            );
            if upsert {
                sql.push_str(
                    " ON CONFLICT (id) DO UPDATE SET text = excluded.text, namespace = \
                     excluded.namespace, metadata = excluded.metadata",
                );
            }
            let params: Vec<Value> = batch
                .iter()
                .flat_map(|r| {
                    [
                        json!(r.id),
                        json!(r.text),
                        json!(r.namespace.clone().unwrap_or_default()),
                        json!(py_json(&Value::Object(r.metadata.clone()), None)),
                    ]
                })
                .collect();
            d1.query(&sql, &params).await?;
        }
        Ok(())
    }

    /// The D1 rows (`id`, `text`, `namespace`, `metadata`) of these ids.
    pub async fn d1_get_by_ids(
        &self,
        table_name: &str,
        ids: &[String],
    ) -> Result<Vec<Map<String, Value>>> {
        let table = table_name_of(table_name)?;
        let d1 = self.d1()?;
        let mut rows = Vec::new();
        for batch in ids.chunks(D1_MAX_PARAMS) {
            let placeholders = vec!["?"; batch.len()].join(", ");
            let sql = format!(
                "SELECT id, text, namespace, metadata FROM {table} WHERE id IN ({placeholders})"
            );
            let params: Vec<Value> = batch.iter().map(|id| json!(id)).collect();
            rows.extend(d1.query(&sql, &params).await?);
        }
        Ok(rows)
    }

    /// Deletes the D1 rows of these ids.
    pub async fn d1_delete(&self, table_name: &str, ids: &[String]) -> Result<()> {
        let table = table_name_of(table_name)?;
        let d1 = self.d1()?;
        for batch in ids.chunks(D1_MAX_PARAMS) {
            let placeholders = vec!["?"; batch.len()].join(", ");
            let params: Vec<Value> = batch.iter().map(|id| json!(id)).collect();
            d1.query(&format!("DELETE FROM {table} WHERE id IN ({placeholders})"), &params).await?;
        }
        Ok(())
    }

    /// D1 rows whose metadata has, for each key, one of the values, with
    /// the conditions joined by `operation` (`AND` or `OR`), like Python's
    /// `d1_metadata_query`. Keys are letters, digits and `_`.
    pub async fn d1_metadata_query(
        &self,
        table_name: &str,
        filters: &[(String, Vec<String>)],
        operation: &str,
    ) -> Result<Vec<Map<String, Value>>> {
        let table = table_name_of(table_name)?;
        if !matches!(operation, "AND" | "OR") {
            return Err(Error::InvalidInput("operation must be 'AND' or 'OR'".into()));
        }
        let mut clauses = Vec::new();
        let mut params = Vec::new();
        for (key, values) in filters {
            if values.is_empty() {
                continue;
            }
            if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return Err(Error::InvalidInput(format!(
                    "Invalid metadata key '{key}': keys must be alphanumeric with underscores only"
                )));
            }
            let placeholders = vec!["?"; values.len()].join(",");
            clauses.push(format!(
                "EXISTS (SELECT 1 FROM json_each({table}.metadata, ?) WHERE json_each.value IN \
                 ({placeholders}))"
            ));
            params.push(json!(format!("$.{key}")));
            params.extend(values.iter().map(|v| json!(v)));
        }
        if clauses.is_empty() {
            return Ok(Vec::new());
        }
        let sql =
            format!("SELECT * FROM {table} WHERE {}", clauses.join(&format!(" {operation} ")));
        self.d1()?.query(&sql, &params).await
    }
}

fn table_name_of(name: &str) -> Result<String> {
    table_name(name)
}

/// Python's `_combine_vectorize_and_d1_data`.
fn combine(vectors: &[Value], rows: &[Map<String, Value>]) -> Vec<Document> {
    let texts: std::collections::HashMap<&str, &str> = rows
        .iter()
        .filter_map(|row| Some((row.get("id")?.as_str()?, row.get("text")?.as_str().unwrap_or(""))))
        .collect();
    vectors
        .iter()
        .map(|vector| {
            let id = vector.get("id").and_then(Value::as_str);
            let mut metadata = Map::new();
            if let Some(Value::Object(stored)) = vector.get("metadata") {
                metadata.extend(stored.clone());
            }
            if let Some(namespace) = vector.get("namespace") {
                metadata.insert("_namespace".into(), namespace.clone());
            }
            if let Some(values) = vector.get("values") {
                metadata.insert("_values".into(), values.clone());
            }
            Document {
                id: id.map(str::to_owned),
                page_content: id
                    .and_then(|id| texts.get(id))
                    .map(|t| (*t).to_owned())
                    .unwrap_or_default(),
                metadata,
            }
        })
        .collect()
}

#[async_trait]
impl VectorStore for CloudflareVectorize {
    /// Inserts (not upserts) the documents, with their ids or random ones.
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        let ids: Vec<String> =
            documents.iter().map(|d| d.id.clone().unwrap_or_else(uuid4)).collect();
        let metadatas: Vec<Map<String, Value>> =
            documents.iter().map(|d| d.metadata.clone()).collect();
        let texts: Vec<String> = documents.into_iter().map(|d| d.page_content).collect();
        let options = AddOptions { ids: Some(ids), ..AddOptions::default() };
        self.add_texts(&texts, Some(&metadatas), &options).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        self.delete_with(ids, &DeleteOptions::default()).await
    }

    /// A closure filter runs on the returned matches; use
    /// [`SearchOptions::filter`] to filter on the server.
    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let hits = self.similarity_search_with_options(query, k, &SearchOptions::default()).await?;
        Ok(hits.into_iter().filter(|hit| filter.is_none_or(|keep| keep(&hit.document))).collect())
    }

    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let query_vector = self.embeddings.embed_query(query).await?;
        let options = SearchOptions { return_values: true, ..SearchOptions::default() };
        let hits = self
            .search_by_vector(&query_vector, k, &options)
            .await?
            .into_iter()
            .filter(|(document, _, _)| filter.is_none_or(|keep| keep(document)))
            .filter_map(|(document, score, vector)| {
                Some(ScoredVector { document, score, vector: vector? })
            })
            .collect();
        Ok(VectorCandidates { query_vector, hits })
    }
}
