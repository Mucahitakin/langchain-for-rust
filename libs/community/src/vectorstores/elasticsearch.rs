//! Elasticsearch, through its REST API, as `ElasticVectorSearch` of
//! `@langchain/community`.
//!
//! [`ElasticVectorSearch`] keeps documents in one index, with the text under
//! `text`, the metadata under `metadata` and the embedding in a
//! `dense_vector` field `embedding`, and searches with approximate kNN; it
//! can also combine kNN with a BM25 `match` on the text through a reciprocal
//! rank fusion (RRF) retriever.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_community::vectorstores::{ElasticAuth, ElasticFilter, ElasticVectorSearch};
//! use langchain_core::{Document, SecretString, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//!
//! let auth = ElasticAuth::ApiKey(SecretString::from_env("ELASTIC_API_KEY")?);
//! let store = ElasticVectorSearch::cloud("my-deployment:ZXhhbXBsZS5jb20kYWJjJGRlZg==", auth, "docs", Arc::new(HashEmbeddings::new(8)))?
//!     .with_filter(ElasticFilter::new().eq("lang", "en"));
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
    ElasticFilter, IndexClient, METADATA_FIELD, TEXT_FIELD, VECTOR_FIELD, base64_decode,
    basic_credentials, check_write, document_ids, fetch_size,
};

const PROVIDER: &str = "elasticsearch";
/// Largest `num_candidates` Elasticsearch accepts.
const MAX_CANDIDATES: usize = 10_000;
/// `num_candidates` used unless set, or `k` when that is larger.
const DEFAULT_CANDIDATES: usize = 100;

/// How a `dense_vector` field compares vectors, fixed when the index is
/// created. Scores are those Elasticsearch reports, so higher is closer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ElasticSimilarity {
    /// Cosine (the default); scores are `(1 + cosine) / 2`.
    #[default]
    Cosine,
    /// Euclidean distance; scores are `1 / (1 + distance²)`.
    L2Norm,
    /// Dot product of unit vectors; scores are `(1 + dot) / 2`.
    DotProduct,
    /// Dot product of any vectors, mapped to a positive score.
    MaxInnerProduct,
}

impl ElasticSimilarity {
    fn name(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::L2Norm => "l2_norm",
            Self::DotProduct => "dot_product",
            Self::MaxInnerProduct => "max_inner_product",
        }
    }
}

/// The `index_options.type` of a `dense_vector` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElasticIndexType {
    /// HNSW graph over full floats.
    Hnsw,
    /// HNSW over vectors quantized to 8 bits.
    Int8Hnsw,
    /// HNSW over vectors quantized to 4 bits.
    Int4Hnsw,
    /// HNSW over better binary quantization.
    BbqHnsw,
    /// Brute force over full floats.
    Flat,
    /// Brute force over 8-bit vectors.
    Int8Flat,
    /// Brute force over 4-bit vectors.
    Int4Flat,
    /// Brute force over better binary quantization.
    BbqFlat,
}

impl ElasticIndexType {
    fn name(self) -> &'static str {
        match self {
            Self::Hnsw => "hnsw",
            Self::Int8Hnsw => "int8_hnsw",
            Self::Int4Hnsw => "int4_hnsw",
            Self::BbqHnsw => "bbq_hnsw",
            Self::Flat => "flat",
            Self::Int8Flat => "int8_flat",
            Self::Int4Flat => "int4_flat",
            Self::BbqFlat => "bbq_flat",
        }
    }

    fn is_hnsw(self) -> bool {
        matches!(self, Self::Hnsw | Self::Int8Hnsw | Self::Int4Hnsw | Self::BbqHnsw)
    }
}

/// The `index_options` of the vector field. Without them the server picks
/// its default for its version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticIndexOptions {
    /// The index structure.
    pub kind: ElasticIndexType,
    /// Neighbors per HNSW node (server default 16); HNSW types only.
    pub m: Option<u32>,
    /// Candidates kept while building the HNSW graph (server default 100);
    /// HNSW types only.
    pub ef_construction: Option<u32>,
}

impl ElasticIndexOptions {
    /// Options with the server's defaults for `kind`.
    pub fn new(kind: ElasticIndexType) -> Self {
        Self { kind, m: None, ef_construction: None }
    }

    fn to_json(self) -> Value {
        let mut options = json!({"type": self.kind.name()});
        if self.kind.is_hnsw() {
            if let Some(m) = self.m {
                options["m"] = json!(m);
            }
            if let Some(ef) = self.ef_construction {
                options["ef_construction"] = json!(ef);
            }
        }
        options
    }
}

/// How requests authenticate.
#[derive(Clone)]
pub enum ElasticAuth {
    /// An API key, sent as `Authorization: ApiKey <key>`: the encoded key
    /// that Elasticsearch shows when it creates one.
    ApiKey(SecretString),
    /// HTTP basic authentication.
    Basic {
        /// The user name.
        username: String,
        /// The password.
        password: SecretString,
    },
    /// A bearer token, such as an OAuth2 access token.
    Bearer(SecretString),
}

/// Settings of hybrid search: kNN and a BM25 `match` on the text, fused by
/// an RRF retriever.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticHybrid {
    /// How much lower ranks count; at least 1 (server default 60).
    pub rank_constant: u32,
    /// Hits each retriever contributes; raised to the result size if lower.
    pub rank_window_size: usize,
}

impl Default for ElasticHybrid {
    fn default() -> Self {
        Self { rank_constant: 60, rank_window_size: 100 }
    }
}

/// Turns an Elastic Cloud id (`name:base64(host$es-id$kibana-id)`) into the
/// URL of its Elasticsearch endpoint.
///
/// ```
/// use langchain_community::vectorstores::elasticsearch::cloud_id_to_url;
///
/// // "us-east-1.aws.found.io$abc123$kib456"
/// let id = "demo:dXMtZWFzdC0xLmF3cy5mb3VuZC5pbyRhYmMxMjMka2liNDU2";
/// assert_eq!(cloud_id_to_url(id).unwrap(), "https://abc123.us-east-1.aws.found.io");
/// ```
pub fn cloud_id_to_url(cloud_id: &str) -> Result<String> {
    let invalid = || Error::Config("the Elastic Cloud id is not valid".into());
    let encoded = cloud_id.trim().rsplit_once(':').map_or(cloud_id.trim(), |(_, e)| e);
    let decoded =
        String::from_utf8(base64_decode(encoded).ok_or_else(invalid)?).map_err(|_| invalid())?;
    let mut parts = decoded.split('$');
    let (Some(host), Some(es)) = (parts.next(), parts.next()) else { return Err(invalid()) };
    let (host, mut port) = match host.rsplit_once(':') {
        Some((host, port)) => (host, port),
        None => (host, "443"),
    };
    let es = match es.split_once(':') {
        Some((es, es_port)) => {
            port = es_port;
            es
        }
        None => es,
    };
    let label = |s: &str| {
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-.".contains(&b))
    };
    if !label(host) || !label(es) || port.parse::<u16>().is_err() {
        return Err(invalid());
    }
    Ok(if port == "443" {
        format!("https://{es}.{host}")
    } else {
        format!("https://{es}.{host}:{port}")
    })
}

/// A [`VectorStore`] backed by one Elasticsearch index.
///
/// The index is created on first write (or with
/// [`create_index`](Self::create_index)) with a `dense_vector` field of the
/// configured [`ElasticSimilarity`] and [`ElasticIndexOptions`], a `text`
/// field for BM25, and metadata strings mapped as `keyword`. Writes go
/// through the bulk API with `refresh=wait_for` (see
/// [`with_refresh`](Self::with_refresh)), so they are searchable on return;
/// a document whose id exists replaces it, and documents without an id get
/// a random UUID.
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) sends an [`ElasticFilter`] (or
/// [`with_query_filter`](Self::with_query_filter) any query) as the kNN
/// `filter`, which Elasticsearch applies while searching. The closure passed
/// to [`VectorStore::similarity_search`] runs here: the store fetches `k * 4`
/// hits, applies it and keeps the best `k`.
///
/// # Scores
///
/// The `_score` of Elasticsearch, higher is closer (see
/// [`ElasticSimilarity`]); in hybrid mode, the RRF score.
#[derive(Clone)]
pub struct ElasticVectorSearch {
    index: IndexClient,
    embeddings: Arc<dyn Embeddings>,
    similarity: ElasticSimilarity,
    index_options: Option<ElasticIndexOptions>,
    num_candidates: Option<usize>,
    filter: Option<Value>,
    hybrid: Option<ElasticHybrid>,
}

impl ElasticVectorSearch {
    /// Connects without credentials to `url`, such as
    /// `http://localhost:9200`.
    pub fn new(url: &str, index: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), None, index, embeddings)
    }

    /// Connects to an Elastic Cloud deployment by its cloud id.
    pub fn cloud(
        cloud_id: &str,
        auth: ElasticAuth,
        index: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        let url = cloud_id_to_url(cloud_id)?;
        Self::with_config(HttpConfig::new(url), Some(auth), index, embeddings)
    }

    /// Connects with `ELASTIC_CLOUD_ID` or `ELASTIC_URL`, and with
    /// `ELASTIC_API_KEY`, or `ELASTIC_USERNAME` and `ELASTIC_PASSWORD`, when
    /// set.
    pub fn from_env(index: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let auth = if var("ELASTIC_API_KEY").is_some() {
            Some(ElasticAuth::ApiKey(SecretString::from_env("ELASTIC_API_KEY")?))
        } else if let Some(username) = var("ELASTIC_USERNAME") {
            Some(ElasticAuth::Basic {
                username,
                password: SecretString::from_env("ELASTIC_PASSWORD")?,
            })
        } else {
            None
        };
        let url = match (var("ELASTIC_CLOUD_ID"), var("ELASTIC_URL")) {
            (Some(id), _) => cloud_id_to_url(&id)?,
            (None, Some(url)) => url,
            (None, None) => {
                return Err(Error::Config("set ELASTIC_CLOUD_ID or ELASTIC_URL".into()));
            }
        };
        Self::with_config(HttpConfig::new(url), auth, index, embeddings)
    }

    /// Connects with custom timeouts, limits or retries and optional
    /// credentials. Plain HTTP is accepted only for loopback addresses unless
    /// `allow_insecure_http` is set.
    pub fn with_config(
        config: HttpConfig,
        auth: Option<ElasticAuth>,
        index: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        let mut http = HttpClient::new(PROVIDER, config)?;
        match &auth {
            Some(ElasticAuth::ApiKey(key)) => {
                http = http.with_secret("authorization", "ApiKey ", key)?
            }
            Some(ElasticAuth::Bearer(token)) => {
                http = http.with_secret("authorization", "Bearer ", token)?;
            }
            Some(ElasticAuth::Basic { username, password }) => {
                let credentials = basic_credentials(username, password);
                http = http
                    .with_secret("authorization", "Basic ", &credentials)?
                    .with_redacted(password);
            }
            None => {}
        }
        Ok(Self {
            index: IndexClient::new(http, PROVIDER, index)?,
            embeddings,
            similarity: ElasticSimilarity::default(),
            index_options: None,
            num_candidates: None,
            filter: None,
            hybrid: None,
        })
    }

    /// Sets the similarity of the vector field when the store creates the
    /// index.
    #[must_use]
    pub fn with_similarity(mut self, similarity: ElasticSimilarity) -> Self {
        self.similarity = similarity;
        self
    }

    /// Sets the `index_options` of the vector field when the store creates
    /// the index.
    #[must_use]
    pub fn with_index_options(mut self, options: ElasticIndexOptions) -> Self {
        self.index_options = Some(options);
        self
    }

    /// Sets `num_candidates`, the candidates each shard considers: more is
    /// slower and more accurate. It is raised to the number of hits asked
    /// for and capped at 10,000; the default is 100.
    #[must_use]
    pub fn with_num_candidates(mut self, num_candidates: usize) -> Self {
        self.num_candidates = Some(num_candidates);
        self
    }

    /// Sends this filter with every search.
    #[must_use]
    pub fn with_filter(mut self, filter: ElasticFilter) -> Self {
        self.filter = (!filter.is_empty()).then(|| filter.to_json());
        self
    }

    /// Sends this query, in Elasticsearch's own DSL, as the filter of every
    /// search.
    #[must_use]
    pub fn with_query_filter(mut self, filter: Value) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Makes text searches hybrid: kNN and a BM25 `match` on the text, fused
    /// by an RRF retriever. The server must support retrievers and RRF
    /// (Elasticsearch 8.14 and later, with a license that includes them);
    /// otherwise searches fail with its error. Searches by vector stay kNN.
    #[must_use]
    pub fn with_hybrid(mut self, hybrid: ElasticHybrid) -> Self {
        self.hybrid = Some(hybrid);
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
        let mut vector = json!({
            "type": "dense_vector",
            "dims": dimension,
            "index": true,
            "similarity": self.similarity.name(),
        });
        if let Some(options) = self.index_options {
            vector["index_options"] = options.to_json();
        }
        json!({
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
                    VECTOR_FIELD: vector,
                }
            }
        })
    }

    /// Creates the index for vectors of `dimension` unless it exists.
    pub async fn create_index(&self, dimension: usize) -> Result<()> {
        if dimension == 0 || dimension > 4096 {
            return Err(Error::InvalidInput("dimension must be between 1 and 4096".into()));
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
        let hits = self.query(None, vector, k, filter, false).await?;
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
        self.query(None, vector, k, filter, true).await
    }

    /// The body of a search: kNN, or hybrid when `text` is given and hybrid
    /// search is on.
    pub fn search_body(
        &self,
        text: Option<&str>,
        vector: &[f32],
        size: usize,
        with_vectors: bool,
    ) -> Value {
        let candidates =
            self.num_candidates.unwrap_or(DEFAULT_CANDIDATES).max(size).min(MAX_CANDIDATES);
        let mut knn = json!({
            "field": VECTOR_FIELD,
            "query_vector": vector,
            "k": size,
            "num_candidates": candidates,
        });
        if let Some(filter) = &self.filter {
            knn["filter"] = filter.clone();
        }
        let mut body = match (text, self.hybrid) {
            (Some(text), Some(hybrid)) => {
                let mut lexical = json!({"bool": {"must": {"match": {TEXT_FIELD: text}}}});
                if let Some(filter) = &self.filter {
                    lexical["bool"]["filter"] = filter.clone();
                }
                json!({"retriever": {"rrf": {
                    "retrievers": [
                        {"standard": {"query": lexical}},
                        {"knn": knn},
                    ],
                    "rank_constant": hybrid.rank_constant.max(1),
                    "rank_window_size": hybrid.rank_window_size.max(size),
                }}})
            }
            _ => json!({ "knn": knn }),
        };
        body["size"] = json!(size);
        if with_vectors {
            // Elasticsearch 9.2+ leaves vectors out of `_source`; `fields`
            // returns them on every version.
            body["fields"] = json!([VECTOR_FIELD]);
        } else {
            body["_source"] = json!({"excludes": [VECTOR_FIELD]});
        }
        body
    }

    async fn query(
        &self,
        text: Option<&str>,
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
        let body = self.search_body(text, vector, size, with_vectors);
        let mut hits = self.index.search(&body, with_vectors).await?;
        if let Some(keep) = filter {
            hits.retain(|hit| keep(&hit.document));
        }
        hits.truncate(k);
        Ok(hits)
    }
}

#[async_trait]
impl VectorStore for ElasticVectorSearch {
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
        let hits = self.query(Some(query), &vector, k, filter, false).await?;
        Ok(hits
            .into_iter()
            .map(|h| ScoredDocument { document: h.document, score: h.score })
            .collect())
    }

    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let query_vector = self.embeddings.embed_query(query).await?;
        let hits = self.query(Some(query), &query_vector, k, filter, true).await?;
        Ok(VectorCandidates { query_vector, hits })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::vectorstores::search_common::base64_encode;

    #[test]
    fn decodes_cloud_ids() {
        let id = |raw: &str| format!("name:{}", base64_encode(raw.as_bytes()));
        assert_eq!(
            cloud_id_to_url(&id("eu.example.io$es1$kb1")).unwrap(),
            "https://es1.eu.example.io"
        );
        assert_eq!(
            cloud_id_to_url(&id("eu.example.io:9243$es1$kb1")).unwrap(),
            "https://es1.eu.example.io:9243"
        );
        assert_eq!(
            cloud_id_to_url(&id("eu.example.io$es1:9200$kb1")).unwrap(),
            "https://es1.eu.example.io:9200"
        );
        // Without the name prefix, and without padding.
        let bare = base64_encode(b"eu.example.io$es1$kb1");
        assert_eq!(
            cloud_id_to_url(bare.trim_end_matches('=')).unwrap(),
            "https://es1.eu.example.io"
        );
        for bad in
            ["", "name:!!!", &id("only-host"), &id("h$e/vil$k"), &id("h:99999$e$k"), &id("h@x$e$k")]
        {
            assert!(cloud_id_to_url(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn index_options_keep_hnsw_parameters_for_hnsw_only() {
        let hnsw = ElasticIndexOptions {
            kind: ElasticIndexType::Int8Hnsw,
            m: Some(32),
            ef_construction: Some(200),
        };
        assert_eq!(hnsw.to_json(), json!({"type": "int8_hnsw", "m": 32, "ef_construction": 200}));
        let flat =
            ElasticIndexOptions { m: Some(32), ..ElasticIndexOptions::new(ElasticIndexType::Flat) };
        assert_eq!(flat.to_json(), json!({"type": "flat"}));
    }
}
