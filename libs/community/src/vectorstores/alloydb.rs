//! Google AlloyDB for PostgreSQL, langchain-google-alloydb-pg's
//! `AlloyDBEngine` and `AlloyDBVectorStore`: langchain-postgres v2's store
//! ([`PGVectorStore`]) with AlloyDB's ScaNN and IVF indexes, image
//! embeddings and `set_maintenance_work_mem`.
//!
//! Connections use plain PostgreSQL parameters, a connection string, or
//! [`AlloyDBEngine::from_instance`], which connects as the AlloyDB Python
//! Connector does for asyncpg (ephemeral client certificates from the
//! AlloyDB Admin API, direct TLS 1.3 to port 5433, and IAM database
//! authentication with an `alloydb.login` token as the password).
//!
//! [`AlloyDBEmbeddings`] embeds queries in the database with
//! `google_ml_integration`; given to a store with
//! [`PGVectorStore::with_inline_embeddings`], texts and queries are
//! embedded inline in the SQL (`embed_query_inline_template`).

use std::ops::Deref;
use std::sync::Arc;

use async_trait::async_trait;
use base64::Engine as _;
use langchain_core::vectorstores::{Filter, ScoredDocument};
use langchain_core::{Document, Embeddings, Error, Result, VectorStore};
use langchain_http::{HttpClient, HttpConfig, TokenSource};
use serde_json::{Map, Value};

use super::pgvector::v2::{
    DistanceStrategy, IndexBase, PGEngine, PGVectorStore, QueryOptions, StoreOptions, VectorIndex,
};
use super::pgvector::{ConnectOptions, Pool};

pub use langchain_google_vertexai::GoogleCredentials;

pub use super::alloydb_connector::{ALLOYDB_API_ENDPOINT, AlloyDBInstance, IPTypes};
pub use super::pgvector::v2::InlineEmbeddings;

/// `USER_AGENT` of langchain-google-alloydb-pg.
pub(crate) const USER_AGENT: &str = "langchain-google-alloydb-pg-python/0.17.0";

const MAX_INT32: i64 = i32::MAX as i64;

/// `IVFIndex`: AlloyDB's IVF index, `lists = 100`, `quantizer = sq8`.
#[derive(Debug, Clone, PartialEq)]
pub struct IVFIndex {
    /// Shared fields.
    pub base: IndexBase,
    /// `lists`.
    pub lists: i64,
}

impl Default for IVFIndex {
    fn default() -> Self {
        Self { base: IndexBase::default(), lists: 100 }
    }
}

impl VectorIndex for IVFIndex {
    fn base(&self) -> &IndexBase {
        &self.base
    }
    fn index_type(&self) -> &str {
        "ivf"
    }
    fn index_options(&self) -> String {
        format!("(lists = {}, quantizer = sq8)", self.lists)
    }
}

/// `IVFQueryOptions`: `SET LOCAL ivf.probes = 1` by default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IVFQueryOptions {
    /// `probes`.
    pub probes: i64,
}

impl Default for IVFQueryOptions {
    fn default() -> Self {
        Self { probes: 1 }
    }
}

impl QueryOptions for IVFQueryOptions {
    fn to_parameter(&self) -> Vec<String> {
        vec![format!("ivf.probes = {}", self.probes)]
    }
}

/// `ScaNNIndex` `mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaNNMode {
    /// `AUTO`: the server picks the number of leaves (the table needs at
    /// least 10,000 rows).
    Auto,
    /// `MANUAL`: uses `num_leaves`.
    Manual,
}

impl ScaNNMode {
    /// Python's `mode` string, upper-cased: `AUTO` or `MANUAL`.
    pub fn parse(mode: &str) -> Result<Self> {
        match mode.to_uppercase().as_str() {
            "AUTO" => Ok(Self::Auto),
            "MANUAL" => Ok(Self::Manual),
            _ => Err(Error::InvalidInput(format!(
                "Invalid mode '{mode}'. Supported modes are 'AUTO' and 'MANUAL'."
            ))),
        }
    }
}

/// `ScaNNIndex`: `num_leaves = 5`, `quantizer = sq8`, extension
/// `alloydb_scann`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScaNNIndex {
    /// Shared fields; `extension_name` is `alloydb_scann` by default.
    pub base: IndexBase,
    num_leaves: i64,
    mode: Option<ScaNNMode>,
}

impl Default for ScaNNIndex {
    fn default() -> Self {
        Self {
            base: IndexBase {
                extension_name: Some("alloydb_scann".into()),
                ..IndexBase::default()
            },
            num_leaves: 5,
            mode: None,
        }
    }
}

impl ScaNNIndex {
    /// A ScaNN index, validated as in `__post_init__`: `num_leaves`
    /// between 1 and 2^31 - 1.
    pub fn new(base: IndexBase, num_leaves: i64, mode: Option<ScaNNMode>) -> Result<Self> {
        if !(1..=MAX_INT32).contains(&num_leaves) {
            return Err(Error::InvalidInput(format!(
                "num_leaves must be an integer between 1 and {MAX_INT32}."
            )));
        }
        let index = Self { base, num_leaves, mode };
        super::pgvector::v2::validate_index_pub(&index)?;
        Ok(index)
    }

    /// `num_leaves`.
    pub fn num_leaves(&self) -> i64 {
        self.num_leaves
    }

    /// `mode`.
    pub fn mode(&self) -> Option<ScaNNMode> {
        self.mode
    }
}

impl VectorIndex for ScaNNIndex {
    fn base(&self) -> &IndexBase {
        &self.base
    }
    fn index_type(&self) -> &str {
        "ScaNN"
    }
    fn index_options(&self) -> String {
        match self.mode {
            Some(ScaNNMode::Auto) => "(mode = 'AUTO')".into(),
            Some(ScaNNMode::Manual) => {
                format!("(mode = 'MANUAL', num_leaves = {}, quantizer = sq8)", self.num_leaves)
            }
            None => format!("(num_leaves = {}, quantizer = sq8)", self.num_leaves),
        }
    }
    fn get_index_function(&self) -> String {
        match self.base.distance_strategy {
            DistanceStrategy::Euclidean => "l2",
            DistanceStrategy::CosineDistance => "cosine",
            DistanceStrategy::InnerProduct => "dot_prod",
        }
        .into()
    }
}

/// `ScaNNQueryOptions`: `scann.num_leaves_to_search = 1`,
/// `scann.pre_reordering_num_neighbors = -1` and, when set,
/// `scann.pct_leaves_to_search`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScaNNQueryOptions {
    num_leaves_to_search: i64,
    pre_reordering_num_neighbors: i64,
    pct_leaves_to_search: Option<f64>,
}

impl Default for ScaNNQueryOptions {
    fn default() -> Self {
        Self {
            num_leaves_to_search: 1,
            pre_reordering_num_neighbors: -1,
            pct_leaves_to_search: None,
        }
    }
}

impl ScaNNQueryOptions {
    /// Options validated as in `__post_init__`.
    pub fn new(
        num_leaves_to_search: i64,
        pre_reordering_num_neighbors: i64,
        pct_leaves_to_search: Option<f64>,
    ) -> Result<Self> {
        if !(0..=MAX_INT32).contains(&num_leaves_to_search) {
            return Err(Error::InvalidInput(format!(
                "num_leaves_to_search must be an integer between 0 and {MAX_INT32}."
            )));
        }
        if !(-1..=MAX_INT32).contains(&pre_reordering_num_neighbors) {
            return Err(Error::InvalidInput(format!(
                "pre_reordering_num_neighbors must be an integer between -1 and {MAX_INT32}."
            )));
        }
        if let Some(pct) = pct_leaves_to_search
            && !(0.0..=100.0).contains(&pct)
        {
            return Err(Error::InvalidInput(
                "pct_leaves_to_search must be between 0 and 100.".into(),
            ));
        }
        Ok(Self { num_leaves_to_search, pre_reordering_num_neighbors, pct_leaves_to_search })
    }
}

impl QueryOptions for ScaNNQueryOptions {
    fn to_parameter(&self) -> Vec<String> {
        let mut params = vec![
            format!("scann.num_leaves_to_search = {}", self.num_leaves_to_search),
            format!("scann.pre_reordering_num_neighbors = {}", self.pre_reordering_num_neighbors),
        ];
        if let Some(pct) = self.pct_leaves_to_search {
            // Python writes an int as an int and a float with `repr`.
            let literal = if pct.fract() == 0.0 && pct.abs() < 1e16 {
                format!("{pct:.1}")
            } else {
                format!("{pct}")
            };
            params.push(format!("scann.pct_leaves_to_search = {literal}"));
        }
        params
    }
}

/// `AlloyDBEngine` without the connector: a [`PGEngine`] on a plain
/// PostgreSQL connection.
#[derive(Debug, Clone)]
pub struct AlloyDBEngine {
    engine: PGEngine,
}

impl Deref for AlloyDBEngine {
    type Target = PGEngine;
    fn deref(&self) -> &PGEngine {
        &self.engine
    }
}

fn quote_value(value: &str) -> String {
    format!("'{}'", value.replace('\\', "\\\\").replace('\'', "\\'"))
}

impl AlloyDBEngine {
    /// `from_engine`: an engine on an existing pool.
    pub fn from_pool(pool: Pool) -> Self {
        Self { engine: PGEngine::from_pool(pool) }
    }

    /// `from_connection_string` / `from_engine_args`: the URL must use the
    /// `postgresql+asyncpg` driver, as in Python; the driver suffix is
    /// dropped before connecting.
    pub async fn from_connection_string(url: &str, options: &ConnectOptions) -> Result<Self> {
        let Some(rest) = url.strip_prefix("postgresql+asyncpg") else {
            return Err(Error::InvalidInput("Driver must be type 'postgresql+asyncpg'".into()));
        };
        let url = format!("postgresql{rest}");
        Ok(Self { engine: PGEngine::from_connection_string(&url, options).await? })
    }

    /// An engine from host, port, database, user and password (an AlloyDB
    /// instance's IP, or the Auth Proxy's local address).
    pub async fn from_params(
        host: &str,
        port: u16,
        database: &str,
        user: &str,
        password: &str,
        options: &ConnectOptions,
    ) -> Result<Self> {
        let config = format!(
            "host={} port={port} dbname={} user={} password={}",
            quote_value(host),
            quote_value(database),
            quote_value(user),
            quote_value(password)
        );
        Ok(Self { engine: PGEngine::from_connection_string(&config, options).await? })
    }

    /// `from_instance`: through the AlloyDB connector. With both `user`
    /// and `password` the connection uses them; with neither it uses IAM
    /// database authentication as `iam_account_email` or the principal of
    /// the application default credentials.
    pub async fn from_instance(
        instance: AlloyDBInstance,
        database: &str,
        user: Option<&str>,
        password: Option<&str>,
        iam_account_email: Option<&str>,
        options: &ConnectOptions,
    ) -> Result<Self> {
        let pool = super::alloydb_connector::connect(
            instance,
            database,
            user,
            password,
            iam_account_email,
            options,
        )
        .await?;
        Ok(Self::from_pool(pool))
    }

    /// The v2 engine.
    pub fn engine(&self) -> &PGEngine {
        &self.engine
    }
}

/// Embeds images given by URI, the `embed_images` / `embed_image` method
/// Python looks for on the embedding service (for example
/// `VertexAIEmbeddings` with a multimodal model).
#[async_trait]
pub trait ImageEmbeddings: Send + Sync {
    /// One vector per URI.
    async fn embed_images(&self, uris: &[String]) -> Result<Vec<Vec<f32>>>;
}

/// `AlloyDBVectorStore`: a [`PGVectorStore`] with image methods and
/// `set_maintenance_work_mem`. Every v2 method is reachable through
/// `Deref`.
pub struct AlloyDBVectorStore {
    store: PGVectorStore,
    images: Option<Arc<dyn ImageEmbeddings>>,
    http: HttpConfig,
    gcs: HttpConfig,
    gcs_token: Option<Arc<dyn TokenSource>>,
}

impl std::fmt::Debug for AlloyDBVectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlloyDBVectorStore").field("store", &self.store).finish_non_exhaustive()
    }
}

impl Deref for AlloyDBVectorStore {
    type Target = PGVectorStore;
    fn deref(&self) -> &PGVectorStore {
        &self.store
    }
}

impl AlloyDBVectorStore {
    /// `create`, as [`PGVectorStore::create`].
    pub async fn create(
        engine: &AlloyDBEngine,
        embedding_service: Arc<dyn Embeddings>,
        table_name: &str,
        options: StoreOptions,
    ) -> Result<Self> {
        let store = PGVectorStore::create(engine, embedding_service, table_name, options).await?;
        Ok(Self::from_store(store))
    }

    /// Wraps a v2 store.
    pub fn from_store(store: PGVectorStore) -> Self {
        Self {
            store,
            images: None,
            http: HttpConfig::new("https://localhost"),
            gcs: HttpConfig::new("https://storage.googleapis.com"),
            gcs_token: None,
        }
    }

    /// The image embedding model used by the image methods.
    #[must_use]
    pub fn with_image_embeddings(mut self, images: Arc<dyn ImageEmbeddings>) -> Self {
        self.images = Some(images);
        self
    }

    /// Limits for `http(s)://` image downloads (the base URL is ignored;
    /// each image's own origin is used).
    #[must_use]
    pub fn with_http_config(mut self, config: HttpConfig) -> Self {
        self.http = config;
        self
    }

    /// The Cloud Storage endpoint and the token for `gs://` images.
    /// Without a token, Application Default Credentials are used, as
    /// `storage.Client()` does.
    #[must_use]
    pub fn with_gcs(mut self, config: HttpConfig, token: Option<Arc<dyn TokenSource>>) -> Self {
        self.gcs = config;
        self.gcs_token = token;
        self
    }

    /// `_encode_image`: the base64 bytes of a `gs://bucket/object`, an
    /// `http(s)://` URL or a local file.
    pub async fn encode_image(&self, uri: &str) -> Result<String> {
        let bytes = if let Some(rest) = uri.strip_prefix("gs://")
            && let Some((bucket, object)) = rest.split_once('/')
        {
            let token: Arc<dyn TokenSource> = match &self.gcs_token {
                Some(token) => token.clone(),
                None => Arc::new(GoogleCredentials::application_default()?),
            };
            let http = HttpClient::new("gcs", self.gcs.clone())?.with_token_source(
                "authorization",
                "Bearer ",
                token,
            );
            let path = format!("/storage/v1/b/{}/o/{}?alt=media", encode(bucket), encode(object));
            http.get_bytes(&path).await?.to_vec()
        } else if uri.starts_with("http://") || uri.starts_with("https://") {
            let (origin, path) = split_url(uri)?;
            let mut config = self.http.clone();
            config.base_url = origin;
            HttpClient::new("image", config)?.get_bytes(&path).await?.to_vec()
        } else {
            tokio::fs::read(uri)
                .await
                .map_err(|e| Error::InvalidInput(format!("cannot read image {uri}: {e}")))?
        };
        Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
    }

    /// `_images_embedding_helper`.
    async fn images_embedding_helper(&self, uris: &[String]) -> Result<Vec<Vec<f32>>> {
        let Some(images) = &self.images else {
            return Err(Error::Config(
                "Please use an embedding model that supports image embedding.".into(),
            ));
        };
        images.embed_images(uris).await.map_err(|e| {
            Error::Config(format!(
                "Make sure your selected embedding model supports list of image URIs as \
                 input. {e}"
            ))
        })
    }

    /// `aadd_images`: embeds the images and stores each with its base64
    /// bytes as content (or its URI with `store_uri_only`). Without
    /// metadatas each row gets `{"image_uri": uri}`; with `store_uri_only`
    /// given metadatas get `image_uri` where missing.
    pub async fn add_images(
        &self,
        uris: &[String],
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<Option<String>>>,
        store_uri_only: bool,
    ) -> Result<Vec<String>> {
        let metadatas = match metadatas {
            None => uris
                .iter()
                .map(|uri| {
                    let mut m = Map::new();
                    m.insert("image_uri".into(), Value::String(uri.clone()));
                    m
                })
                .collect(),
            Some(mut metadatas) => {
                if store_uri_only {
                    for (i, m) in metadatas.iter_mut().enumerate() {
                        if !m.contains_key("image_uri") {
                            let uri = uris.get(i).ok_or_else(|| {
                                Error::InvalidInput("list index out of range".into())
                            })?;
                            m.insert("image_uri".into(), Value::String(uri.clone()));
                        }
                    }
                }
                metadatas
            }
        };
        let texts = if store_uri_only {
            uris.to_vec()
        } else {
            let mut texts = Vec::with_capacity(uris.len());
            for uri in uris {
                texts.push(self.encode_image(uri).await?);
            }
            texts
        };
        let embeddings = self.images_embedding_helper(uris).await?;
        self.store.add_embeddings(texts, embeddings, Some(metadatas), ids).await
    }

    /// `asimilarity_search_image`: the documents closest to an image.
    pub async fn similarity_search_image(
        &self,
        image_uri: &str,
        k: Option<usize>,
        filter: Option<&Value>,
    ) -> Result<Vec<Document>> {
        let embedding = self
            .images_embedding_helper(&[image_uri.to_owned()])
            .await?
            .into_iter()
            .next()
            .ok_or_else(|| Error::InvalidInput("list index out of range".into()))?;
        Ok(self
            .store
            .similarity_search_with_score_by_vector(&embedding, k, filter)
            .await?
            .into_iter()
            .map(|(d, _)| d)
            .collect())
    }

    /// `set_maintenance_work_mem`: `SET maintenance_work_mem TO '<n> MB'`
    /// on one pooled connection, for building a ScaNN index.
    pub async fn set_maintenance_work_mem(&self, num_leaves: i64, vector_size: i64) -> Result<()> {
        let sql = format!(
            "SET maintenance_work_mem TO '{} MB';",
            maintenance_work_mem(num_leaves, vector_size)
        );
        self.store.execute(&sql, &[]).await.map(|_| ())
    }
}

/// `round(50 * num_leaves * vector_size * 4 / 1024 / 1024) + 1`, with
/// Python's round half to even.
pub fn maintenance_work_mem(num_leaves: i64, vector_size: i64) -> i64 {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let mb = (50.0 * num_leaves as f64 * vector_size as f64 * 4.0 / 1024.0 / 1024.0)
        .round_ties_even() as i64;
    mb + 1
}

fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// The origin and the path (with query) of a URL.
fn split_url(uri: &str) -> Result<(String, String)> {
    let parsed =
        url::Url::parse(uri).map_err(|e| Error::InvalidInput(format!("invalid image URL: {e}")))?;
    let origin = parsed.origin().ascii_serialization();
    let mut path = parsed.path().to_owned();
    if let Some(query) = parsed.query() {
        path.push('?');
        path.push_str(query);
    }
    Ok((origin, path))
}

#[async_trait]
impl VectorStore for AlloyDBVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        self.store.add_documents(documents).await
    }
    async fn delete(&self, ids: &[String]) -> Result<()> {
        self.store.delete(ids).await
    }
    async fn get_by_ids(&self, ids: &[String]) -> Result<Vec<Document>> {
        self.store.get_by_ids(ids).await
    }
    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        self.store.similarity_search(query, k, filter).await
    }
    async fn similarity_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        self.store.similarity_search_by_vector(embedding, k, filter).await
    }
    async fn similarity_search_with_native_filter(
        &self,
        query: &str,
        k: usize,
        filter: &Value,
    ) -> Result<Vec<ScoredDocument>> {
        self.store.similarity_search_with_native_filter(query, k, filter).await
    }
    async fn max_marginal_relevance_search(
        &self,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda: f32,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        self.store.max_marginal_relevance_search(query, k, fetch_k, lambda, filter).await
    }
    fn relevance_score(&self, score: f32) -> f32 {
        self.store.relevance_score(score)
    }
}

/// `AlloyDBEmbeddings`: query embeddings computed by the database's
/// `google_ml_integration` model `model_id`.
#[derive(Debug, Clone)]
pub struct AlloyDBEmbeddings {
    pool: Pool,
    model_id: String,
}

impl AlloyDBEmbeddings {
    /// `create`: checks the extension (creating `google_ml_integration`
    /// 1.5.3 when missing), the `enable_model_support` flag and the model,
    /// as `AlloyDBModelManager` does.
    pub async fn create(engine: &AlloyDBEngine, model_id: &str) -> Result<Self> {
        let pool = engine.engine().pool().clone();
        let client = pool.get().await.map_err(crate::postgres::pool_error)?;
        client
            .batch_execute(
                "\n    DO $$\n    BEGIN\n    IF NOT EXISTS (\n      SELECT 1 FROM pg_extension WHERE \
                 extname = 'google_ml_integration' )\n      THEN CREATE EXTENSION \
                 google_ml_integration VERSION '1.5.3' CASCADE;\n    END IF;\n    END\n    $$;\n    ",
            )
            .await
            .map_err(crate::postgres::database)?;
        let first_text = |rows: Vec<tokio_postgres::Row>| -> Option<String> {
            rows.first().and_then(|r| r.try_get::<_, Option<String>>(0).ok().flatten())
        };
        let version = first_text(
            client
                .query(
                    "SELECT extversion FROM pg_extension WHERE extname = 'google_ml_integration';",
                    &[],
                )
                .await
                .map_err(crate::postgres::database)?,
        )
        .unwrap_or_default();
        let flag = first_text(
            client
                .query(
                    "SELECT setting FROM pg_settings where name = \
                     'google_ml_integration.enable_model_support';",
                    &[],
                )
                .await
                .map_err(crate::postgres::database)?,
        );
        if version.as_str() < "1.5.3" {
            return Err(Error::Config(
                "Please upgrade google_ml_integration EXTENSION to version 1.5.3 or above.".into(),
            ));
        }
        if flag.as_deref() != Some("on") {
            return Err(Error::Config(
                "google_ml_integration.enable_model_support DB Flag not set.".into(),
            ));
        }
        // `__aget_model`: any failure means no model.
        let sql = format!(
            "SELECT * FROM\n        google_ml.list_model('{model_id}')\n        AS t(model_id VARCHAR,\n        \
             model_availability text,\n        model_request_url VARCHAR,\n        model_provider \
             google_ml.model_provider,\n        model_type google_ml.model_type,\n        \
             model_qualified_name VARCHAR,\n        model_auth_type google_ml.auth_type,\n        \
             model_auth_id VARCHAR,\n        header_gen_fn VARCHAR,\n        input_transform_fn \
             VARCHAR,\n        output_transform_fn VARCHAR,\n        input_batch_transform_fn \
             VARCHAR,\n        output_batch_transform_fn VARCHAR)"
        );
        let exists = match client.query(&sql, &[]).await {
            Ok(rows) => {
                if rows.is_empty() {
                    return Err(Error::Parse("list index out of range".into()));
                }
                true
            }
            Err(_) => false,
        };
        if !exists {
            return Err(Error::InvalidInput(format!("Model {model_id} does not exist.")));
        }
        Ok(Self { pool, model_id: model_id.to_owned() })
    }

    /// The model.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }
}

#[async_trait]
impl Embeddings for AlloyDBEmbeddings {
    async fn embed_documents(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Err(Error::InvalidInput(
            "Embedding functions are not implemented. Use VertexAIEmbeddings interface instead."
                .into(),
        ))
    }

    /// `SELECT embedding(:model_id, :query)::vector`.
    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let client = self.pool.get().await.map_err(crate::postgres::pool_error)?;
        let rows = client
            .query("SELECT embedding($1, $2)::vector::text", &[&self.model_id, &text])
            .await
            .map_err(crate::postgres::database)?;
        let text: String = rows
            .first()
            .ok_or_else(|| Error::Parse("no embedding returned".into()))?
            .try_get(0)
            .map_err(crate::postgres::database)?;
        super::pgvector::v2::parse_vector(&text)
    }
}

impl InlineEmbeddings for AlloyDBEmbeddings {
    fn embed_query_inline_template(&self, param_name: &str) -> Result<String> {
        let valid = param_name.strip_prefix(':').is_some_and(|name| {
            let mut chars = name.chars();
            chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        });
        if !valid {
            return Err(Error::InvalidInput(format!("Invalid parameter name: {param_name}")));
        }
        let clean_model_id = self.model_id.replace('\'', "''");
        Ok(format!("embedding('{clean_model_id}', {param_name})::vector"))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[tokio::test]
    async fn inline_embedding_templates() {
        let manager =
            deadpool_postgres::Manager::new(tokio_postgres::Config::new(), tokio_postgres::NoTls);
        let pool = deadpool_postgres::Pool::builder(manager).build().unwrap();
        let embeddings = AlloyDBEmbeddings { pool, model_id: "it's".into() };
        assert_eq!(
            embeddings.embed_query_inline_template(":content").unwrap(),
            "embedding('it''s', :content)::vector"
        );
        assert!(embeddings.embed_query_inline_template("content; DROP").is_err());
        assert!(embeddings.embed_documents(&["a".into()]).await.is_err());
    }

    #[test]
    fn scann_and_ivf_options_match_python() {
        assert_eq!(ScaNNIndex::default().index_options(), "(num_leaves = 5, quantizer = sq8)");
        let auto =
            ScaNNIndex::new(ScaNNIndex::default().base, 7, Some(ScaNNMode::parse("auto").unwrap()))
                .unwrap();
        assert_eq!(auto.index_options(), "(mode = 'AUTO')");
        let manual = ScaNNIndex::new(IndexBase::default(), 7, Some(ScaNNMode::Manual)).unwrap();
        assert_eq!(manual.index_options(), "(mode = 'MANUAL', num_leaves = 7, quantizer = sq8)");
        assert_eq!(manual.get_index_function(), "cosine");
        assert!(ScaNNIndex::new(IndexBase::default(), 0, None).is_err());
        assert!(ScaNNMode::parse("fast").is_err());
        assert_eq!(IVFIndex::default().index_options(), "(lists = 100, quantizer = sq8)");
        assert_eq!(IVFQueryOptions { probes: 4 }.to_parameter(), ["ivf.probes = 4"]);
        assert_eq!(
            ScaNNQueryOptions::default().to_parameter(),
            ["scann.num_leaves_to_search = 1", "scann.pre_reordering_num_neighbors = -1"]
        );
        let pct = ScaNNQueryOptions::new(0, 10, Some(2.5)).unwrap();
        assert_eq!(pct.to_parameter()[2], "scann.pct_leaves_to_search = 2.5");
        assert!(ScaNNQueryOptions::new(-1, -1, None).is_err());
        assert!(ScaNNQueryOptions::new(1, -2, None).is_err());
        assert!(ScaNNQueryOptions::new(1, 1, Some(101.0)).is_err());
    }

    #[test]
    fn maintenance_memory_rounds_like_python() {
        // 50 * 1000 * 768 * 4 bytes = 146.48 MB -> 146, + 1.
        assert_eq!(maintenance_work_mem(1000, 768), 147);
        assert_eq!(maintenance_work_mem(5, 3), 1);
    }
}
