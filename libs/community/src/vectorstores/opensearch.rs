//! OpenSearch, through its REST API and the k-NN plugin, as
//! `OpenSearchVectorStore` of `@langchain/community`.
//!
//! [`OpenSearchVectorStore`] keeps documents in one index, with the text
//! under `text`, the metadata under `metadata` and the embedding in a
//! `knn_vector` field `embedding`, and searches with the `knn` query.
//!
//! Authentication is HTTP basic (or none). AWS SigV4 signing, which Amazon
//! OpenSearch Service and OpenSearch Serverless with IAM need, is not
//! supported yet; use fine-grained access control with a master user, or a
//! signing proxy.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::{OpenSearchFilter, OpenSearchVectorStore};
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let store = OpenSearchVectorStore::new("http://localhost:9200", "docs", Arc::new(HashEmbeddings::new(8)))?
//!     .with_filter(OpenSearchFilter::new().eq("lang", "en"));
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Value, json};

use super::common::check_vector;
use super::search_common::{
    ElasticFilter, IndexClient, METADATA_FIELD, TEXT_FIELD, VECTOR_FIELD, basic_credentials,
    check_write, document_ids, fetch_size,
};

const PROVIDER: &str = "opensearch";

/// A filter in OpenSearch's query DSL, which is that of Elasticsearch.
pub type OpenSearchFilter = ElasticFilter;

/// The k-NN engine of the vector field, fixed when the index is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpenSearchEngine {
    /// Faiss (the default), with efficient filtering.
    #[default]
    Faiss,
    /// Lucene, with efficient filtering.
    Lucene,
}

impl OpenSearchEngine {
    fn name(self) -> &'static str {
        match self {
            Self::Faiss => "faiss",
            Self::Lucene => "lucene",
        }
    }
}

/// The space type of the vector field. Scores are those OpenSearch reports,
/// so higher is closer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpenSearchSpace {
    /// Euclidean distance (the default, as in `@langchain/community`);
    /// scores are `1 / (1 + distance²)`.
    #[default]
    L2,
    /// Cosine; scores are `(1 + cosine) / 2`. Faiss supports it from
    /// OpenSearch 2.19.
    CosineSimil,
    /// Inner product, mapped to a positive score.
    InnerProduct,
}

impl OpenSearchSpace {
    fn name(self) -> &'static str {
        match self {
            Self::L2 => "l2",
            Self::CosineSimil => "cosinesimil",
            Self::InnerProduct => "innerproduct",
        }
    }
}

/// How requests authenticate.
#[derive(Clone)]
pub enum OpenSearchAuth {
    /// HTTP basic authentication, as the security plugin and Amazon
    /// OpenSearch Service's fine-grained access control accept.
    Basic {
        /// The user name.
        username: String,
        /// The password.
        password: SecretString,
    },
}

/// A [`VectorStore`] backed by one OpenSearch index with the k-NN plugin.
///
/// The index is created on first write (or with
/// [`create_index`](Self::create_index)) with `index.knn` on, an HNSW
/// `knn_vector` field of the configured [`OpenSearchEngine`] and
/// [`OpenSearchSpace`], a `text` field, and metadata strings mapped as
/// `keyword`. Writes go through the bulk API with `refresh=wait_for` (see
/// [`with_refresh`](Self::with_refresh)); a document whose id exists replaces
/// it, and documents without an id get a random UUID.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) sends an [`OpenSearchFilter`] (or
/// [`with_query_filter`](Self::with_query_filter) any query) as the `filter`
/// of the `knn` query, which both engines apply while searching. The closure
/// passed to [`VectorStore::similarity_search`] runs here: the store fetches
/// `k * 4` hits, applies it and keeps the best `k`.
///
/// # Scores
///
/// The `_score` of OpenSearch, higher is closer (see [`OpenSearchSpace`]).
#[derive(Clone)]
pub struct OpenSearchVectorStore {
    index: IndexClient,
    embeddings: Arc<dyn Embeddings>,
    engine: OpenSearchEngine,
    space: OpenSearchSpace,
    m: Option<u32>,
    ef_construction: Option<u32>,
    filter: Option<Value>,
}

impl OpenSearchVectorStore {
    /// Connects without credentials to `url`, such as
    /// `http://localhost:9200`.
    pub fn new(url: &str, index: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), None, index, embeddings)
    }

    /// Connects with `OPENSEARCH_URL`, and with `OPENSEARCH_USERNAME` and
    /// `OPENSEARCH_PASSWORD` when set.
    pub fn from_env(index: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let url = var("OPENSEARCH_URL")
            .ok_or_else(|| Error::Config("OPENSEARCH_URL is not set".into()))?;
        let auth = match var("OPENSEARCH_USERNAME") {
            Some(username) => Some(OpenSearchAuth::Basic {
                username,
                password: SecretString::from_env("OPENSEARCH_PASSWORD")?,
            }),
            None => None,
        };
        Self::with_config(HttpConfig::new(url), auth, index, embeddings)
    }

    /// Connects with custom timeouts, limits or retries and optional
    /// credentials. Plain HTTP is accepted only for loopback addresses unless
    /// `allow_insecure_http` is set.
    pub fn with_config(
        config: HttpConfig,
        auth: Option<OpenSearchAuth>,
        index: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        let mut http = HttpClient::new(PROVIDER, config)?;
        if let Some(OpenSearchAuth::Basic { username, password }) = &auth {
            let credentials = basic_credentials(username, password);
            http =
                http.with_secret("authorization", "Basic ", &credentials)?.with_redacted(password);
        }
        Ok(Self {
            index: IndexClient::new(http, PROVIDER, index)?,
            embeddings,
            engine: OpenSearchEngine::default(),
            space: OpenSearchSpace::default(),
            m: None,
            ef_construction: None,
            filter: None,
        })
    }

    /// Sets the engine when the store creates the index.
    #[must_use]
    pub fn with_engine(mut self, engine: OpenSearchEngine) -> Self {
        self.engine = engine;
        self
    }

    /// Sets the space type when the store creates the index.
    #[must_use]
    pub fn with_space_type(mut self, space: OpenSearchSpace) -> Self {
        self.space = space;
        self
    }

    /// Sets the HNSW parameters `m` and `ef_construction` when the store
    /// creates the index; `None` keeps the server's default.
    #[must_use]
    pub fn with_hnsw(mut self, m: Option<u32>, ef_construction: Option<u32>) -> Self {
        self.m = m;
        self.ef_construction = ef_construction;
        self
    }

    /// Sends this filter with every search.
    #[must_use]
    pub fn with_filter(mut self, filter: OpenSearchFilter) -> Self {
        self.filter = (!filter.is_empty()).then(|| filter.to_json());
        self
    }

    /// Sends this query, in OpenSearch's own DSL, as the filter of every
    /// search.
    #[must_use]
    pub fn with_query_filter(mut self, filter: Value) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Whether writes wait until they are searchable (`refresh=wait_for`,
    /// the default). Turn it off for large imports.
    #[must_use]
    pub fn with_refresh(mut self, refresh: bool) -> Self {
        self.index.refresh = refresh;
        self
    }

    /// The index settings and mappings the store creates.
    pub fn index_definition(&self, dimension: usize) -> Value {
        let mut parameters = serde_json::Map::new();
        if let Some(m) = self.m {
            parameters.insert("m".into(), json!(m));
        }
        if let Some(ef) = self.ef_construction {
            parameters.insert("ef_construction".into(), json!(ef));
        }
        let mut method = json!({
            "name": "hnsw",
            "engine": self.engine.name(),
            "space_type": self.space.name(),
        });
        if !parameters.is_empty() {
            method["parameters"] = Value::Object(parameters);
        }
        json!({
            "settings": {"index": {"knn": true}},
            "mappings": {
                "dynamic_templates": [{
                    "metadata_strings": {
                        "path_match": format!("{METADATA_FIELD}.*"),
                        "match_mapping_type": "string",
                        "mapping": {"type": "keyword"}
                    }
                }],
                "properties": {
                    TEXT_FIELD: {"type": "text"},
                    METADATA_FIELD: {"type": "object"},
                    VECTOR_FIELD: {"type": "knn_vector", "dimension": dimension, "method": method},
                }
            }
        })
    }

    /// Creates the index for vectors of `dimension` unless it exists.
    pub async fn create_index(&self, dimension: usize) -> Result<()> {
        if dimension == 0 || dimension > 16_000 {
            return Err(Error::InvalidInput("dimension must be between 1 and 16000".into()));
        }
        self.index.create(&self.index_definition(dimension)).await
    }

    /// Deletes the index and everything in it.
    pub async fn delete_index(&self) -> Result<()> {
        self.index.delete_index().await
    }

    /// Stores documents with vectors computed elsewhere, returning their ids.
    pub async fn add_vectors(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        let Some(dimension) = check_write(&documents, &vectors)? else { return Ok(Vec::new()) };
        self.create_index(dimension).await?;
        self.index.upsert(documents, vectors).await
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

    /// The body of a `knn` search for `size` hits.
    pub fn search_body(&self, vector: &[f32], size: usize, with_vectors: bool) -> Value {
        let mut knn = json!({"vector": vector, "k": size});
        if let Some(filter) = &self.filter {
            knn["filter"] = filter.clone();
        }
        let mut body = json!({
            "size": size,
            "query": {"knn": {VECTOR_FIELD: knn}},
        });
        if !with_vectors {
            body["_source"] = json!({"excludes": [VECTOR_FIELD]});
        }
        body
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
        let size = fetch_size(k, filter.is_some());
        let body = self.search_body(vector, size, with_vectors);
        let mut hits = self.index.search(&body, with_vectors).await?;
        if let Some(keep) = filter {
            hits.retain(|hit| keep(&hit.document));
        }
        hits.truncate(k);
        Ok(hits)
    }
}

#[async_trait]
impl VectorStore for OpenSearchVectorStore {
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
        self.index.delete(ids).await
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
