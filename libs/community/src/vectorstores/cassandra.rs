//! Apache Cassandra 5 and ScyllaDB, through the pure-Rust `scylla` driver,
//! as `CassandraStore` of `@langchain/community`.
//!
//! [`CassandraStore`] keeps documents in one table with a `vector<float, n>`
//! column, a Storage-Attached Index (SAI) on it, and an SAI index on the
//! entries of a `map<text, text>` of metadata, and searches with
//! `ORDER BY vector ANN OF ?`. Statements that carry values are prepared
//! and bound; only validated keyspace and table names are spliced into CQL.
//! TLS goes through rustls.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::{
//!     CassandraConnectOptions, CassandraFilter, CassandraStore,
//! };
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let options = CassandraConnectOptions::new(["127.0.0.1:9042"]);
//! let store = CassandraStore::connect(&options, "ks", "docs", 8, Arc::new(HashEmbeddings::new(8)))
//!     .await?
//!     .with_filter(CassandraFilter::new().eq("lang", "en"))?;
//! store.setup().await?;
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use scylla::client::session_builder::SessionBuilder;
use scylla::statement::prepared::PreparedStatement;
use scylla::value::CqlValue;
use serde_json::{Map, Value};

use super::common::{OVERFETCH, check_vector, check_vectors, fresh_id, redact, shorten};

/// The driver's session, shared by stores; see [`connect_session`].
pub use scylla::client::session::Session as CassandraSession;

const PROVIDER: &str = "cassandra";
/// Ids per delete statement.
const DELETE_BATCH: usize = 100;
/// Largest `LIMIT` asked of an ANN query (Cassandra's own cap is 1000).
const MAX_LIMIT: usize = 1000;
/// Statements run concurrently by a write.
const CONCURRENCY: usize = 16;

/// The similarity function of the vector index, fixed when it is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CassandraSimilarity {
    /// Cosine (the default). Scores are `(1 + cosine) / 2`.
    #[default]
    Cosine,
    /// Dot product, for normalized vectors. Scores are `(1 + dot) / 2`.
    DotProduct,
    /// Euclidean distance. Scores are `1 / (1 + distance²)`.
    Euclidean,
}

impl CassandraSimilarity {
    fn index_option(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::DotProduct => "dot_product",
            Self::Euclidean => "euclidean",
        }
    }

    fn function(self) -> &'static str {
        match self {
            Self::Cosine => "similarity_cosine",
            Self::DotProduct => "similarity_dot_product",
            Self::Euclidean => "similarity_euclidean",
        }
    }
}

/// How to reach the cluster.
#[derive(Clone)]
pub struct CassandraConnectOptions {
    contact_points: Vec<String>,
    credentials: Option<(String, SecretString)>,
    tls: bool,
    root_certificates: Vec<rustls::pki_types::CertificateDer<'static>>,
    connect_timeout: Duration,
}

impl fmt::Debug for CassandraConnectOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CassandraConnectOptions")
            .field("contact_points", &self.contact_points)
            .field("username", &self.credentials.as_ref().map(|(user, _)| user))
            .field("tls", &self.tls)
            .field("root_certificates", &self.root_certificates.len())
            .field("connect_timeout", &self.connect_timeout)
            .finish()
    }
}

impl CassandraConnectOptions {
    /// Contact points as `host:port`, such as `127.0.0.1:9042`, without
    /// credentials or TLS.
    pub fn new<S: Into<String>>(contact_points: impl IntoIterator<Item = S>) -> Self {
        Self {
            contact_points: contact_points.into_iter().map(Into::into).collect(),
            credentials: None,
            tls: false,
            root_certificates: Vec::new(),
            connect_timeout: Duration::from_secs(10),
        }
    }

    /// Reads `CASSANDRA_CONTACT_POINTS` (comma-separated `host:port`), and
    /// `CASSANDRA_USERNAME` and `CASSANDRA_PASSWORD` when set. TLS is on
    /// when `CASSANDRA_TLS` is `1` or `true`.
    pub fn from_env() -> Result<Self> {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let points = var("CASSANDRA_CONTACT_POINTS")
            .ok_or_else(|| Error::Config("CASSANDRA_CONTACT_POINTS is not set".into()))?;
        let mut options = Self::new(points.split(',').map(str::trim).filter(|p| !p.is_empty()));
        if let Some(user) = var("CASSANDRA_USERNAME") {
            options = options.with_credentials(user, SecretString::from_env("CASSANDRA_PASSWORD")?);
        }
        options.tls =
            var("CASSANDRA_TLS").is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Ok(options)
    }

    /// Authenticates with a user name and password.
    #[must_use]
    pub fn with_credentials(mut self, username: impl Into<String>, password: SecretString) -> Self {
        self.credentials = Some((username.into(), password));
        self
    }

    /// Encrypts connections with TLS, trusting the system's certificates
    /// (or the Mozilla roots when there are none) and those added with
    /// [`with_root_certificate_pem`](Self::with_root_certificate_pem).
    #[must_use]
    pub fn with_tls(mut self, on: bool) -> Self {
        self.tls = on;
        self
    }

    /// Also trusts the certificates in this PEM text, and turns TLS on.
    pub fn with_root_certificate_pem(mut self, pem: &[u8]) -> Result<Self> {
        use rustls::pki_types::CertificateDer;
        use rustls::pki_types::pem::PemObject;

        let before = self.root_certificates.len();
        for certificate in CertificateDer::pem_slice_iter(pem) {
            let certificate = certificate
                .map_err(|e| Error::InvalidInput(format!("bad PEM certificate: {e}")))?;
            self.root_certificates.push(certificate);
        }
        if self.root_certificates.len() == before {
            return Err(Error::InvalidInput("no certificate found in PEM text".into()));
        }
        self.tls = true;
        Ok(self)
    }

    /// Sets the deadline for connecting (default 10 seconds).
    #[must_use]
    pub fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    fn tls_config(&self) -> Result<Arc<rustls::ClientConfig>> {
        let mut roots = rustls::RootCertStore::empty();
        let native = rustls_native_certs::load_native_certs();
        let _ = roots.add_parsable_certificates(native.certs);
        if roots.is_empty() {
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        }
        for certificate in &self.root_certificates {
            roots
                .add(certificate.clone())
                .map_err(|e| Error::InvalidInput(format!("unusable root certificate: {e}")))?;
        }
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let config = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| Error::InvalidInput(format!("TLS setup failed: {e}")))?
            .with_root_certificates(roots)
            .with_no_client_auth();
        Ok(Arc::new(config))
    }

    fn redact(&self, text: &str) -> String {
        match &self.credentials {
            Some((_, password)) => redact(text, &[password]),
            None => text.to_owned(),
        }
    }
}

/// Opens a session to the cluster. Errors never contain the password.
pub async fn connect_session(options: &CassandraConnectOptions) -> Result<Arc<CassandraSession>> {
    if options.contact_points.is_empty() {
        return Err(Error::InvalidInput("no Cassandra contact points given".into()));
    }
    let mut builder = SessionBuilder::new()
        .known_nodes(&options.contact_points)
        .connection_timeout(options.connect_timeout);
    if let Some((user, password)) = &options.credentials {
        builder = builder.user(user.clone(), password.expose().to_owned());
    }
    if options.tls {
        builder = builder.tls_context(Some(options.tls_config()?));
    }
    let session = builder.build().await.map_err(|e| Error::Provider {
        provider: PROVIDER.into(),
        status: None,
        retryable: true,
        message: options.redact(&format!("cannot connect: {e}")),
        retry_after: None,
    })?;
    Ok(Arc::new(session))
}

/// A condition on metadata, applied by Cassandra while searching: equality
/// on the entries of `metadata_s`, which has an SAI index. All conditions
/// must hold. Keys and values are bound as parameters of the prepared
/// statement.
///
/// Values are compared as text, as the store writes them: strings as they
/// are, numbers and booleans as their JSON text (`2020`, `true`).
///
/// ```
/// use langchain_community::vectorstores::CassandraFilter;
///
/// let filter = CassandraFilter::new().eq("lang", "en").eq("year", 2020);
/// let (cql, values) = filter.to_cql().unwrap();
/// assert_eq!(cql, "metadata_s[?] = ? AND metadata_s[?] = ?");
/// assert_eq!(values, ["lang", "en", "year", "2020"]);
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CassandraFilter {
    conditions: Vec<(String, Value)>,
}

impl CassandraFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    /// Requires `key` to equal `value` (a string, number or boolean).
    #[must_use]
    pub fn eq(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.conditions.push((key.into(), value.into()));
        self
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// The `WHERE` condition and the text values bound to its markers.
    pub fn to_cql(&self) -> Result<(String, Vec<String>)> {
        let mut parts = Vec::with_capacity(self.conditions.len());
        let mut values = Vec::with_capacity(self.conditions.len() * 2);
        for (key, value) in &self.conditions {
            let text = scalar_text(value).ok_or_else(|| {
                Error::InvalidInput(
                    "Cassandra filter values must be strings, finite numbers or booleans".into(),
                )
            })?;
            parts.push("metadata_s[?] = ?");
            values.push(key.clone());
            values.push(text);
        }
        Ok((parts.join(" AND "), values))
    }
}

/// The text form of a scalar metadata value, as `metadata_s` holds it.
fn scalar_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Bool(b) => Some(b.to_string()),
        Value::Number(n) if n.as_f64().is_some_and(f64::is_finite) => Some(n.to_string()),
        _ => None,
    }
}

/// Keyspace and table names: a lowercase letter followed by lowercase
/// letters, digits or `_`, so they need no quoting.
fn validate_name(what: &str, name: &str, max: usize) -> Result<()> {
    let mut bytes = name.bytes();
    let valid = name.len() <= max
        && bytes.next().is_some_and(|b| b.is_ascii_lowercase())
        && bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    if !valid {
        return Err(Error::InvalidInput(format!(
            "{what} must be 1 to {max} lowercase letters, digits or `_`, starting with a \
             letter; got {:?}",
            shorten(name)
        )));
    }
    Ok(())
}

/// A [`VectorStore`] backed by one Cassandra table.
///
/// The table is
///
/// ```text
/// id text PRIMARY KEY, content text, metadata text,
/// metadata_s map<text, text>, vector vector<float, n>
/// ```
///
/// with `metadata` holding the whole metadata as JSON text and `metadata_s`
/// its top-level strings, numbers and booleans as text, for filtering.
/// [`setup`](Self::setup) creates the table and both SAI indexes unless they
/// exist (and the keyspace, with
/// [`with_keyspace_replication`](Self::with_keyspace_replication)).
/// Inserts are upserts by nature; documents without an id get a random
/// UUID.
///
/// It needs Cassandra 5.0 or later (or Astra DB, or ScyllaDB with vector
/// search).
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) adds a [`CassandraFilter`] (or
/// [`with_where`](Self::with_where) a raw condition with bound text values)
/// to every search. The closure passed to [`VectorStore::similarity_search`]
/// runs here: the store fetches `k * 4` rows, applies it and keeps the best
/// `k`.
///
/// # Scores
///
/// Cassandra's similarity functions, in `0..=1`, higher is closer (see
/// [`CassandraSimilarity`]).
#[derive(Clone)]
pub struct CassandraStore {
    session: Arc<CassandraSession>,
    embeddings: Arc<dyn Embeddings>,
    keyspace: String,
    table: String,
    dimension: usize,
    similarity: CassandraSimilarity,
    replication: Option<u32>,
    filter: Option<(String, Vec<String>)>,
    statements: Arc<Mutex<HashMap<String, PreparedStatement>>>,
    ready: Arc<AtomicBool>,
}

type Row = (String, Option<String>, Option<String>, f32);
type RowWithVector = (String, Option<String>, Option<String>, f32, Option<Vec<f32>>);

impl CassandraStore {
    /// A store on an open session, for vectors of `dimension`.
    pub fn new(
        session: Arc<CassandraSession>,
        keyspace: &str,
        table: &str,
        dimension: usize,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        validate_name("keyspace names", keyspace, 48)?;
        // Leaves room for the index names, `{table}_metadata_idx`.
        validate_name("table names", table, 34)?;
        if dimension == 0 || dimension > 8192 {
            return Err(Error::InvalidInput("dimension must be between 1 and 8192".into()));
        }
        Ok(Self {
            session,
            embeddings,
            keyspace: keyspace.into(),
            table: table.into(),
            dimension,
            similarity: CassandraSimilarity::default(),
            replication: None,
            filter: None,
            statements: Arc::default(),
            ready: Arc::default(),
        })
    }

    /// Connects with `options` and makes a store; see [`new`](Self::new).
    pub async fn connect(
        options: &CassandraConnectOptions,
        keyspace: &str,
        table: &str,
        dimension: usize,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        validate_name("keyspace names", keyspace, 48)?;
        validate_name("table names", table, 34)?;
        let session = connect_session(options).await?;
        Self::new(session, keyspace, table, dimension, embeddings)
    }

    /// The driver session, for statements of your own.
    pub fn session(&self) -> &Arc<CassandraSession> {
        &self.session
    }

    /// Sets the similarity function of the vector index the store creates,
    /// and of the scores. It must match an existing index's.
    #[must_use]
    pub fn with_similarity(mut self, similarity: CassandraSimilarity) -> Self {
        self.similarity = similarity;
        self
    }

    /// Makes [`setup`](Self::setup) create the keyspace, if missing, with
    /// `SimpleStrategy` and this replication factor. Production clusters
    /// usually want `NetworkTopologyStrategy`; create those yourself.
    #[must_use]
    pub fn with_keyspace_replication(mut self, replication_factor: u32) -> Self {
        self.replication = Some(replication_factor.max(1));
        self
    }

    /// Adds this filter to every search.
    pub fn with_filter(mut self, filter: CassandraFilter) -> Result<Self> {
        self.filter = if filter.is_empty() { None } else { Some(filter.to_cql()?) };
        Ok(self)
    }

    /// Adds this raw `WHERE` condition to every search, with `values` bound
    /// as text to its `?` markers, in order. The CQL is used as written:
    /// never build it from untrusted input. Columns it names need SAI
    /// indexes of your own.
    #[must_use]
    pub fn with_where(mut self, cql: impl Into<String>, values: Vec<String>) -> Self {
        self.filter = Some((cql.into(), values));
        self
    }

    fn qualified(&self) -> String {
        format!("{}.{}", self.keyspace, self.table)
    }

    fn error(&self, what: &str, error: impl fmt::Display) -> Error {
        Error::Provider {
            provider: PROVIDER.into(),
            status: None,
            retryable: false,
            message: format!("{what}: {error}").chars().take(2000).collect(),
            retry_after: None,
        }
    }

    /// The schema statements [`setup`](Self::setup) runs, in order.
    pub fn schema_statements(&self) -> Vec<String> {
        let table = self.qualified();
        let mut statements = Vec::new();
        if let Some(factor) = self.replication {
            statements.push(format!(
                "CREATE KEYSPACE IF NOT EXISTS {} WITH replication = \
                 {{'class': 'SimpleStrategy', 'replication_factor': {factor}}}",
                self.keyspace
            ));
        }
        statements.push(format!(
            "CREATE TABLE IF NOT EXISTS {table} (id text PRIMARY KEY, content text, \
             metadata text, metadata_s map<text, text>, vector vector<float, {}>)",
            self.dimension
        ));
        statements.push(format!(
            "CREATE CUSTOM INDEX IF NOT EXISTS {}_vector_idx ON {table} (vector) USING \
             'StorageAttachedIndex' WITH OPTIONS = {{'similarity_function': '{}'}}",
            self.table,
            self.similarity.index_option()
        ));
        statements.push(format!(
            "CREATE CUSTOM INDEX IF NOT EXISTS {}_metadata_idx ON {table} (ENTRIES(metadata_s)) \
             USING 'StorageAttachedIndex'",
            self.table
        ));
        statements
    }

    /// Creates the table and its indexes unless they exist. Writes call it
    /// once on their own.
    pub async fn setup(&self) -> Result<()> {
        if self.ready.load(Ordering::Acquire) {
            return Ok(());
        }
        // Schema statements carry no values, only validated names.
        for statement in self.schema_statements() {
            self.session
                .query_unpaged(statement, &[])
                .await
                .map_err(|e| self.error("schema change failed", e))?;
        }
        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    /// Drops the table and everything in it.
    pub async fn drop_table(&self) -> Result<()> {
        self.ready.store(false, Ordering::Release);
        self.session
            .query_unpaged(format!("DROP TABLE IF EXISTS {}", self.qualified()), &[])
            .await
            .map_err(|e| self.error("drop failed", e))?;
        self.statements.lock().unwrap_or_else(PoisonError::into_inner).clear();
        Ok(())
    }

    /// The prepared form of `cql`, prepared once per store.
    async fn prepared(&self, cql: String) -> Result<PreparedStatement> {
        let cached =
            self.statements.lock().unwrap_or_else(PoisonError::into_inner).get(&cql).cloned();
        if let Some(statement) = cached {
            return Ok(statement);
        }
        let statement =
            self.session.prepare(cql.clone()).await.map_err(|e| self.error("prepare failed", e))?;
        self.statements
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(cql, statement.clone());
        Ok(statement)
    }

    /// Stores documents with vectors computed elsewhere, returning their ids.
    pub async fn add_vectors(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        use futures::{StreamExt, TryStreamExt, stream};

        let ids = document_ids(&documents)?;
        let Some(dimension) = check_vectors(&vectors, documents.len())? else {
            return Ok(Vec::new());
        };
        if dimension != self.dimension {
            return Err(Error::InvalidInput(format!(
                "vectors have {dimension} dimensions, the table {}",
                self.dimension
            )));
        }
        self.setup().await?;
        let insert = self
            .prepared(format!(
                "INSERT INTO {} (id, content, metadata, metadata_s, vector) VALUES (?, ?, ?, ?, ?)",
                self.qualified()
            ))
            .await?;
        let mut rows = Vec::with_capacity(ids.len());
        for ((id, document), vector) in ids.iter().zip(documents).zip(vectors) {
            let metadata = serde_json::to_string(&document.metadata)
                .map_err(|e| Error::InvalidInput(format!("metadata cannot be encoded: {e}")))?;
            let scalars = flat_metadata(&document.metadata);
            rows.push((id.clone(), document.page_content, metadata, scalars, vector));
        }
        let insert = &insert;
        stream::iter(rows)
            .map(|row| async move {
                self.session
                    .execute_unpaged(insert, row)
                    .await
                    .map(drop)
                    .map_err(|e| self.error("insert failed", e))
            })
            .buffer_unordered(CONCURRENCY)
            .try_collect::<Vec<()>>()
            .await?;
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
            .map(|h| ScoredDocument { document: h.document, score: h.score })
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

    /// The ANN query and its bound values for `limit` rows.
    pub fn search_cql(
        &self,
        vector: &[f32],
        limit: usize,
        with_vectors: bool,
    ) -> (String, Vec<CqlValue>) {
        let as_cql = || CqlValue::Vector(vector.iter().map(|x| CqlValue::Float(*x)).collect());
        let mut values = vec![as_cql()];
        let condition = match &self.filter {
            Some((cql, bound)) => {
                values.extend(bound.iter().cloned().map(CqlValue::Text));
                format!(" WHERE {cql}")
            }
            None => String::new(),
        };
        values.push(as_cql());
        values.push(CqlValue::Int(i32::try_from(limit.min(MAX_LIMIT)).unwrap_or(1000)));
        let extra = if with_vectors { ", vector" } else { "" };
        let cql = format!(
            "SELECT id, content, metadata, {}(vector, ?){extra} FROM {}{condition} \
             ORDER BY vector ANN OF ? LIMIT ?",
            self.similarity.function(),
            self.qualified()
        );
        (cql, values)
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
        if vector.len() != self.dimension {
            return Err(Error::InvalidInput(format!(
                "the query vector has {} dimensions, the table {}",
                vector.len(),
                self.dimension
            )));
        }
        let n = if filter.is_some() { k.saturating_mul(OVERFETCH) } else { k };
        let (cql, values) = self.search_cql(vector, n, with_vectors);
        let statement = self.prepared(cql).await?;
        let result = self
            .session
            .execute_unpaged(&statement, values)
            .await
            .map_err(|e| self.error("search failed", e))?;
        let rows = result.into_rows_result().map_err(|e| self.error("search failed", e))?;
        let mut found: Vec<RowWithVector> = Vec::new();
        if with_vectors {
            for row in rows.rows::<RowWithVector>().map_err(|e| self.error("bad rows", e))? {
                found.push(row.map_err(|e| self.error("bad row", e))?);
            }
        } else {
            for row in rows.rows::<Row>().map_err(|e| self.error("bad rows", e))? {
                let (id, content, metadata, score) = row.map_err(|e| self.error("bad row", e))?;
                found.push((id, content, metadata, score, None));
            }
        }
        let mut hits = Vec::with_capacity(k);
        for (id, content, metadata, score, stored) in found {
            let metadata = metadata
                .and_then(|text| serde_json::from_str::<Map<String, Value>>(&text).ok())
                .unwrap_or_default();
            let document =
                Document { id: Some(id), page_content: content.unwrap_or_default(), metadata };
            if filter.is_some_and(|keep| !keep(&document)) {
                continue;
            }
            let vector = match stored {
                Some(stored) => stored,
                None if with_vectors => {
                    return Err(Error::Parse("Cassandra returned a row without its vector".into()));
                }
                None => Vec::new(),
            };
            hits.push(ScoredVector { document, score, vector });
            if hits.len() == k {
                break;
            }
        }
        Ok(hits)
    }
}

/// The top-level scalars of `metadata`, as text, for `metadata_s`.
fn flat_metadata(metadata: &Map<String, Value>) -> HashMap<String, String> {
    metadata
        .iter()
        .filter_map(|(key, value)| scalar_text(value).map(|text| (key.clone(), text)))
        .collect()
}

/// The ids of a write: the documents' own, or fresh UUIDs.
fn document_ids(documents: &[Document]) -> Result<Vec<String>> {
    documents
        .iter()
        .map(|d| {
            let id = d.id.clone().unwrap_or_else(fresh_id);
            if id.is_empty() || id.len() > 4096 {
                return Err(Error::InvalidInput(format!(
                    "document ids must be 1 to 4096 bytes, got {:?}",
                    shorten(&id)
                )));
            }
            Ok(id)
        })
        .collect()
}

#[async_trait]
impl VectorStore for CassandraStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        document_ids(&documents)?;
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.add_vectors(documents, vectors).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let statement =
            self.prepared(format!("DELETE FROM {} WHERE id IN ?", self.qualified())).await?;
        for chunk in ids.chunks(DELETE_BATCH) {
            self.session
                .execute_unpaged(&statement, (chunk.to_vec(),))
                .await
                .map_err(|e| self.error("delete failed", e))?;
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

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn builds_bound_filters() {
        let (cql, values) = CassandraFilter::new().eq("a", "x'y").eq("b", true).to_cql().unwrap();
        assert_eq!(cql, "metadata_s[?] = ? AND metadata_s[?] = ?");
        assert_eq!(values, ["a", "x'y", "b", "true"]);
        assert!(CassandraFilter::new().eq("a", Value::Null).to_cql().is_err());
        assert!(CassandraFilter::new().eq("a", json!({"n": 1})).to_cql().is_err());
    }

    #[test]
    fn flattens_scalar_metadata() {
        let metadata = Document::new("x")
            .with_metadata("s", "t")
            .with_metadata("n", 2.5)
            .with_metadata("b", false)
            .with_metadata("o", json!({"x": 1}))
            .with_metadata("z", Value::Null)
            .metadata;
        let flat = flat_metadata(&metadata);
        assert_eq!(flat.len(), 3);
        assert_eq!(flat["n"], "2.5");
        assert_eq!(flat["b"], "false");
    }

    #[test]
    fn validates_names() {
        assert!(validate_name("t", "docs_1", 34).is_ok());
        for bad in ["", "Docs", "1a", "_a", "a-b", "a.b", "a;b", "a\"b"] {
            assert!(validate_name("t", bad, 34).is_err(), "{bad}");
        }
    }

    #[test]
    fn redacts_passwords_and_hides_them_from_debug() {
        let options = CassandraConnectOptions::new(["h:9042"])
            .with_credentials("cassandra", SecretString::new("pw-secret-1"));
        assert_eq!(options.redact("auth failed for pw-secret-1"), "auth failed for [REDACTED]");
        assert!(!format!("{options:?}").contains("pw-secret-1"));
        assert!(options.with_root_certificate_pem(b"not pem").is_err());
    }
}
