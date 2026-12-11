//! The vector store.

use std::io;
use std::ops::Range;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::vectorstores::{
    Filter, ScoredDocument, ScoredVector, VectorCandidates, maximal_marginal_relevance,
};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use langchain_http::{HttpClient, HttpConfig};
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use url::Url;

use crate::metadata::{fresh_id, from_pinecone, is_valid_id, to_pinecone, validate_id};
use crate::{API_KEY_VARIABLE, API_VERSION, CONTROL_PLANE_URL, DEFAULT_TEXT_KEY};

const PROVIDER: &str = "pinecone";
/// Pinecone limits for one upsert or delete request.
const MAX_BATCH_VECTORS: usize = 1000;
const MAX_REQUEST_BYTES: usize = 2 * 1024 * 1024;
const MAX_TOP_K: usize = 10_000;
/// How many more matches to fetch when a closure filter will discard some.
const OVERFETCH: usize = 4;

/// A [`VectorStore`] backed by one Pinecone index.
///
/// Document text is stored in the vector's metadata under a text key
/// (default `text`) so searches can return it. Metadata values must be
/// strings, finite numbers, booleans or lists of strings, and keys must not
/// start with `$`; anything else is rejected instead of dropped.
///
/// # Filtering
///
/// The closure passed to [`VectorStore::similarity_search`] runs on this
/// machine and cannot be sent to Pinecone. The store therefore fetches
/// `k * 4` matches (at most 10 000), applies the closure, and keeps the best
/// `k`. A selective closure can return fewer than `k` documents even when
/// more matches exist. For exact results, filter on the server with
/// [`with_metadata_filter`](Self::with_metadata_filter), which Pinecone
/// applies before ranking.
///
/// # Scores
///
/// Scores are returned as Pinecone computes them for the index metric. For
/// `cosine` and `dotproduct` higher is closer; for `euclidean` lower is
/// closer. Results are always ordered best first.
#[derive(Clone)]
pub struct PineconeVectorStore {
    http: HttpClient,
    embeddings: Arc<dyn Embeddings>,
    namespace: String,
    text_key: String,
    metadata_filter: Option<Value>,
    distance: DistanceStrategy,
    sparse: Option<Arc<dyn SparseEmbeddings>>,
}

/// The index metric, langchain-pinecone's `distance_strategy`; it picks
/// the relevance score function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceStrategy {
    /// Cosine (the default): relevance `(s + 1) / 2`.
    #[default]
    Cosine,
    /// Dot product: LangChain's inner product relevance.
    MaxInnerProduct,
    /// Euclidean distance: LangChain's Euclidean relevance.
    EuclideanDistance,
}

/// A sparse vector, Pinecone's `SparseValues`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SparseValues {
    /// Indices of the non-zero entries.
    pub indices: Vec<u32>,
    /// Their values.
    pub values: Vec<f32>,
}

/// Sparse embeddings for [`PineconeVectorStore::with_sparse_embeddings`],
/// the interface of langchain-pinecone's `PineconeSparseEmbeddings`.
#[async_trait]
pub trait SparseEmbeddings: Send + Sync {
    /// Embeds documents to store.
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<SparseValues>>;
    /// Embeds a query.
    async fn embed_query(&self, text: &str) -> Result<SparseValues>;
}

#[derive(Serialize)]
struct Record<'a> {
    id: &'a str,
    #[serde(skip_serializing_if = "<[f32]>::is_empty")]
    values: &'a [f32],
    #[serde(rename = "sparseValues", skip_serializing_if = "Option::is_none")]
    sparse_values: Option<&'a SparseValues>,
    metadata: &'a Map<String, Value>,
}

#[derive(Serialize)]
struct UpsertRequest<'a> {
    vectors: &'a [Record<'a>],
    #[serde(skip_serializing_if = "str::is_empty")]
    namespace: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct QueryRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    vector: Option<&'a [f32]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sparse_vector: Option<&'a SparseValues>,
    top_k: usize,
    #[serde(skip_serializing_if = "str::is_empty")]
    namespace: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    filter: Option<&'a Value>,
    include_metadata: bool,
    include_values: bool,
}

#[derive(Deserialize)]
struct QueryResponse {
    #[serde(default)]
    matches: Vec<Match>,
}

#[derive(Deserialize)]
struct Match {
    id: String,
    #[serde(default)]
    score: f32,
    #[serde(default)]
    values: Vec<f32>,
    #[serde(default, rename = "sparseValues")]
    sparse_values: Option<SparseValues>,
    #[serde(default)]
    metadata: Option<Map<String, Value>>,
}

#[derive(Deserialize)]
struct FetchResponse {
    #[serde(default)]
    vectors: Map<String, Value>,
}

#[derive(Deserialize)]
struct IndexDescription {
    host: String,
}

#[derive(Serialize)]
struct DeleteRequest<'a> {
    ids: &'a [&'a str],
    #[serde(skip_serializing_if = "str::is_empty")]
    namespace: &'a str,
}

impl PineconeVectorStore {
    /// Connects to the index at `host`, such as
    /// `my-index-abc123.svc.us-east1-gcp.pinecone.io`. A bare host gets
    /// `https://` prepended.
    pub fn new(
        host: &str,
        api_key: &SecretString,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        Self::with_config(HttpConfig::new(host), api_key, embeddings)
    }

    /// Like [`new`](Self::new), with the key from `PINECONE_API_KEY`.
    pub fn from_env(host: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        Self::new(host, &SecretString::from_env(API_KEY_VARIABLE)?, embeddings)
    }

    /// Connects with custom timeouts, limits or retries. `config.base_url` is
    /// the index host. Plain HTTP is accepted only for loopback addresses
    /// unless `allow_insecure_http` is set.
    pub fn with_config(
        mut config: HttpConfig,
        api_key: &SecretString,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        config.base_url = host_url(&config.base_url)?;
        let http = HttpClient::new(PROVIDER, config)?
            .with_header("x-pinecone-api-version", API_VERSION)?
            .with_secret("api-key", "", api_key)?;
        Ok(Self {
            http,
            embeddings,
            namespace: String::new(),
            text_key: DEFAULT_TEXT_KEY.to_owned(),
            metadata_filter: None,
            distance: DistanceStrategy::default(),
            sparse: None,
        })
    }

    /// Looks up the host of the index called `index_name` through the control
    /// plane at [`CONTROL_PLANE_URL`] and connects to it.
    pub async fn from_index_name(
        index_name: &str,
        api_key: &SecretString,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        Self::from_index_name_with_config(
            HttpConfig::new(CONTROL_PLANE_URL),
            index_name,
            api_key,
            embeddings,
        )
        .await
    }

    /// Like [`from_index_name`](Self::from_index_name), with the key from
    /// `PINECONE_API_KEY`.
    pub async fn from_index_name_env(
        index_name: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        let api_key = SecretString::from_env(API_KEY_VARIABLE)?;
        Self::from_index_name(index_name, &api_key, embeddings).await
    }

    /// Like [`from_index_name`](Self::from_index_name), with custom settings
    /// for the control plane; `control.base_url` replaces
    /// [`CONTROL_PLANE_URL`]. The data plane reuses the same timeouts, limits
    /// and retries, and is always reached over `https://{host}`.
    pub async fn from_index_name_with_config(
        control: HttpConfig,
        index_name: &str,
        api_key: &SecretString,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        let mut data = control.clone();
        data.base_url = String::new();
        Self::from_index_name_with_configs(control, data, index_name, api_key, embeddings).await
    }

    /// Like [`from_index_name_with_config`](Self::from_index_name_with_config),
    /// with separate settings for the data plane. If `data.base_url` is empty
    /// the store connects to `https://{host}` as described by Pinecone;
    /// otherwise it connects to `data.base_url` instead (a proxy or a local
    /// server), under the same scheme rules as [`with_config`](Self::with_config).
    /// The described host is validated either way.
    pub async fn from_index_name_with_configs(
        control: HttpConfig,
        mut data: HttpConfig,
        index_name: &str,
        api_key: &SecretString,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        validate_index_name(index_name)?;
        let http = HttpClient::new(PROVIDER, control)?
            .with_header("x-pinecone-api-version", API_VERSION)?
            .with_secret("api-key", "", api_key)?;
        let index: IndexDescription =
            http.get_json(&format!("/indexes/{index_name}")).await.map_err(readable)?;
        validate_host(&index.host)?;
        if data.base_url.trim().is_empty() {
            data.base_url = format!("https://{}", index.host);
        }
        Self::with_config(data, api_key, embeddings)
    }

    /// Reads and writes this namespace instead of the default one.
    #[must_use]
    pub fn with_namespace(mut self, namespace: impl Into<String>) -> Self {
        self.namespace = namespace.into();
        self
    }

    /// Stores the document text under this metadata key instead of `text`.
    #[must_use]
    pub fn with_text_key(mut self, text_key: impl Into<String>) -> Self {
        self.text_key = text_key.into();
        self
    }

    /// Sends this Pinecone metadata filter, for example
    /// `{"genre": {"$eq": "drama"}}`, with every query. Unlike the closure
    /// filter it runs on the server before ranking, so `k` results are
    /// returned whenever `k` matching vectors exist.
    #[must_use]
    pub fn with_metadata_filter(mut self, filter: Value) -> Self {
        self.metadata_filter = Some(filter);
        self
    }

    /// `distance_strategy`: the index metric, for relevance scores.
    #[must_use]
    pub fn with_distance_strategy(mut self, distance: DistanceStrategy) -> Self {
        self.distance = distance;
        self
    }

    /// Makes this a store for a sparse index, langchain-pinecone's
    /// `PineconeSparseVectorStore`: records carry `sparse_values` from these
    /// embeddings instead of dense `values`, queries send `sparse_vector`,
    /// and maximal marginal relevance compares sparse vectors. The dense
    /// embeddings are then unused.
    #[must_use]
    pub fn with_sparse_embeddings(mut self, sparse: Arc<dyn SparseEmbeddings>) -> Self {
        self.sparse = Some(sparse);
        self
    }

    /// Stores documents with vectors computed elsewhere, returning their ids.
    /// Every document and vector is checked before anything is sent; a
    /// failure partway through a multi-request upsert can still leave the
    /// earlier batches written.
    pub async fn add_vectors(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        if documents.len() != vectors.len() {
            return Err(Error::InvalidInput(format!(
                "got {} vectors for {} documents",
                vectors.len(),
                documents.len()
            )));
        }
        let prepared = self.prepare(&documents)?;
        self.upsert(prepared, &vectors).await
    }

    /// Searches with a vector computed elsewhere.
    pub async fn search_by_vector(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        check_vector(vector)?;
        let hits = self.query(QueryVector::Dense(vector), k, filter, None, false).await?;
        Ok(hits.into_iter().map(|(hit, _)| hit).collect())
    }

    /// Runs one query. Matches without the text key are skipped, as
    /// langchain-pinecone skips them with a warning.
    async fn query(
        &self,
        vector: QueryVector<'_>,
        k: usize,
        filter: Option<&Filter>,
        native: Option<&Value>,
        include_values: bool,
    ) -> Result<Vec<(ScoredDocument, Match)>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let top_k = if filter.is_some() { k.saturating_mul(OVERFETCH) } else { k };
        let (vector, sparse_vector) = match vector {
            QueryVector::Dense(v) => (Some(v), None),
            QueryVector::Sparse(v) => (None, Some(v)),
        };
        let body = QueryRequest {
            vector,
            sparse_vector,
            top_k: top_k.min(MAX_TOP_K),
            namespace: &self.namespace,
            filter: native.or(self.metadata_filter.as_ref()),
            include_metadata: true,
            include_values,
        };
        let response: QueryResponse = self.post("/query", &body).await?;
        let mut hits: Vec<(ScoredDocument, Match)> = response
            .matches
            .into_iter()
            .filter(|m| m.metadata.as_ref().is_some_and(|md| md.contains_key(&self.text_key)))
            .map(|mut m| {
                let metadata = m.metadata.take().unwrap_or_default();
                let document = from_pinecone(m.id.clone(), metadata, &self.text_key);
                (ScoredDocument { document, score: m.score }, m)
            })
            .filter(|(hit, _)| filter.is_none_or(|keep| keep(&hit.document)))
            .collect();
        hits.truncate(k);
        Ok(hits)
    }

    fn sparse(&self) -> Option<&Arc<dyn SparseEmbeddings>> {
        self.sparse.as_ref()
    }

    /// Assigns ids and converts metadata, failing before any network call.
    fn prepare(&self, documents: &[Document]) -> Result<Vec<(String, Map<String, Value>)>> {
        documents
            .iter()
            .map(|document| {
                let id = document.id.clone().unwrap_or_else(fresh_id);
                validate_id(&id)?;
                Ok((id, to_pinecone(document, &self.text_key)?))
            })
            .collect()
    }

    async fn upsert(
        &self,
        prepared: Vec<(String, Map<String, Value>)>,
        vectors: &[Vec<f32>],
    ) -> Result<Vec<String>> {
        if prepared.len() != vectors.len() {
            return Err(Error::Parse(format!(
                "the embeddings returned {} vectors for {} documents",
                vectors.len(),
                prepared.len()
            )));
        }
        let Some(first) = vectors.first() else { return Ok(Vec::new()) };
        for vector in vectors {
            check_vector(vector)?;
            if vector.len() != first.len() {
                return Err(Error::InvalidInput(format!(
                    "vectors have different dimensions: {} and {}",
                    first.len(),
                    vector.len()
                )));
            }
        }
        let records: Vec<Record<'_>> = prepared
            .iter()
            .zip(vectors)
            .map(|((id, metadata), values)| Record { id, values, sparse_values: None, metadata })
            .collect();
        self.send_records(&records).await?;
        Ok(prepared.into_iter().map(|(id, _)| id).collect())
    }

    async fn upsert_sparse(
        &self,
        prepared: Vec<(String, Map<String, Value>)>,
        vectors: &[SparseValues],
    ) -> Result<Vec<String>> {
        if prepared.len() != vectors.len() {
            return Err(Error::Parse(format!(
                "the sparse embeddings returned {} vectors for {} documents",
                vectors.len(),
                prepared.len()
            )));
        }
        let records: Vec<Record<'_>> = prepared
            .iter()
            .zip(vectors)
            .map(|((id, metadata), sparse)| Record {
                id,
                values: &[],
                sparse_values: Some(sparse),
                metadata,
            })
            .collect();
        self.send_records(&records).await?;
        Ok(prepared.into_iter().map(|(id, _)| id).collect())
    }

    async fn send_records(&self, records: &[Record<'_>]) -> Result<()> {
        for range in self.batches(records)? {
            let body = UpsertRequest { vectors: &records[range], namespace: &self.namespace };
            let _: IgnoredAny = self.post("/vectors/upsert", &body).await?;
        }
        Ok(())
    }

    /// Splits records so each request stays under Pinecone's count and size
    /// limits. Sizes are measured by serializing, so they are exact.
    fn batches(&self, records: &[Record<'_>]) -> Result<Vec<Range<usize>>> {
        let envelope = json_len(&UpsertRequest { vectors: &[], namespace: &self.namespace })?;
        let mut batches = Vec::new();
        let (mut start, mut size) = (0, envelope);
        for (i, record) in records.iter().enumerate() {
            let len = json_len(record)?;
            if envelope + len > MAX_REQUEST_BYTES {
                return Err(Error::LimitExceeded(format!(
                    "document {:?} needs {len} bytes, more than one Pinecone request allows",
                    record.id
                )));
            }
            // One byte for the comma between records.
            let full = i - start == MAX_BATCH_VECTORS || size + 1 + len > MAX_REQUEST_BYTES;
            if i > start && full {
                batches.push(start..i);
                (start, size) = (i, envelope);
            }
            size += len + usize::from(i > start);
        }
        if start < records.len() {
            batches.push(start..records.len());
        }
        Ok(batches)
    }

    async fn post<R: for<'de> Deserialize<'de>>(
        &self,
        path: &str,
        body: &impl Serialize,
    ) -> Result<R> {
        self.http.post_json(path, body).await.map_err(readable)
    }
}

#[async_trait]
impl VectorStore for PineconeVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        // Validate first so bad metadata does not cost an embedding call.
        let prepared = self.prepare(&documents)?;
        let texts: Vec<String> = documents.into_iter().map(|d| d.page_content).collect();
        if let Some(sparse) = self.sparse() {
            let vectors = sparse.embed_documents(&texts).await?;
            return self.upsert_sparse(prepared, &vectors).await;
        }
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.upsert(prepared, &vectors).await
    }

    /// Fetches the records with `GET /vectors/fetch`. langchain-pinecone
    /// itself leaves `get_by_ids` unimplemented; this reads the same
    /// records its searches return.
    async fn get_by_ids(&self, ids: &[String]) -> Result<Vec<Document>> {
        let ids: Vec<&str> = ids.iter().map(String::as_str).filter(|id| is_valid_id(id)).collect();
        let mut out = Vec::new();
        for chunk in ids.chunks(MAX_BATCH_VECTORS) {
            let mut query: Vec<(&str, &str)> = chunk.iter().map(|id| ("ids", *id)).collect();
            if !self.namespace.is_empty() {
                query.push(("namespace", &self.namespace));
            }
            let path = format!("/vectors/fetch?{}", encode_query(&query));
            let response: FetchResponse = self.http.get_json(&path).await.map_err(readable)?;
            let mut found = response.vectors;
            for id in chunk {
                if let Some(record) = found.remove(*id) {
                    let metadata = match record.get("metadata") {
                        Some(Value::Object(m)) => m.clone(),
                        _ => Map::new(),
                    };
                    out.push(from_pinecone((*id).to_owned(), metadata, &self.text_key));
                }
            }
        }
        Ok(out)
    }

    async fn similarity_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        self.search_by_vector(embedding, k, filter).await
    }

    /// `filter` is a Pinecone metadata filter, such as
    /// `{"genre": {"$eq": "drama"}}`, used instead of the store's own.
    async fn similarity_search_with_native_filter(
        &self,
        query: &str,
        k: usize,
        filter: &Value,
    ) -> Result<Vec<ScoredDocument>> {
        let hits = if let Some(sparse) = self.sparse() {
            let vector = sparse.embed_query(query).await?;
            self.query(QueryVector::Sparse(&vector), k, None, Some(filter), false).await?
        } else {
            let vector = self.embeddings.embed_query(query).await?;
            check_vector(&vector)?;
            self.query(QueryVector::Dense(&vector), k, None, Some(filter), false).await?
        };
        Ok(hits.into_iter().map(|(hit, _)| hit).collect())
    }

    fn relevance_score(&self, score: f32) -> f32 {
        match self.distance {
            DistanceStrategy::Cosine => (score + 1.0) / 2.0,
            DistanceStrategy::MaxInnerProduct => {
                if score > 0.0 {
                    1.0 - score
                } else {
                    -score
                }
            }
            DistanceStrategy::EuclideanDistance => 1.0 - score / std::f32::consts::SQRT_2,
        }
    }

    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let query_vector = self.embeddings.embed_query(query).await?;
        check_vector(&query_vector)?;
        let hits = self.query(QueryVector::Dense(&query_vector), k, filter, None, true).await?;
        let hits = hits
            .into_iter()
            .map(|(hit, m)| ScoredVector {
                document: hit.document,
                score: hit.score,
                vector: m.values,
            })
            .collect();
        Ok(VectorCandidates { query_vector, hits })
    }

    /// As langchain-pinecone: `fetch_k` matches with their values, then
    /// maximal marginal relevance. For a sparse store, its
    /// `sparse_maximal_marginal_relevance` over the sparse values.
    async fn max_marginal_relevance_search(
        &self,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda: f32,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        if !(0.0..=1.0).contains(&lambda) {
            return Err(Error::InvalidInput("lambda must be between 0 and 1".into()));
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        if let Some(sparse) = self.sparse() {
            let vector = sparse.embed_query(query).await?;
            let hits =
                self.query(QueryVector::Sparse(&vector), fetch_k, filter, None, true).await?;
            let dense: Vec<Vec<f32>> = {
                let width = hits
                    .iter()
                    .filter_map(|(_, m)| m.sparse_values.as_ref())
                    .chain(std::iter::once(&vector))
                    .flat_map(|v| v.indices.iter().copied())
                    .max()
                    .map_or(0, |m| m as usize + 1);
                let densify = |v: &SparseValues| {
                    let mut out = vec![0.0; width];
                    for (&i, &x) in v.indices.iter().zip(&v.values) {
                        out[i as usize] = x;
                    }
                    out
                };
                std::iter::once(densify(&vector))
                    .chain(hits.iter().map(|(_, m)| {
                        m.sparse_values.as_ref().map_or_else(|| vec![0.0; width], densify)
                    }))
                    .collect()
            };
            let picks = maximal_marginal_relevance(&dense[0], &dense[1..], k, lambda);
            let mut hits: Vec<Option<ScoredDocument>> =
                hits.into_iter().map(|(hit, _)| Some(hit)).collect();
            return Ok(picks.into_iter().filter_map(|i| hits.get_mut(i)?.take()).collect());
        }
        // `top_k=fetch_k`: with `k > fetch_k` at most `fetch_k` come back.
        let candidates = self.similarity_search_with_vectors(query, fetch_k, filter).await?;
        let vectors: Vec<&[f32]> = candidates.hits.iter().map(|h| h.vector.as_slice()).collect();
        let picks = maximal_marginal_relevance(&candidates.query_vector, &vectors, k, lambda);
        let mut hits: Vec<Option<ScoredVector>> = candidates.hits.into_iter().map(Some).collect();
        Ok(picks
            .into_iter()
            .filter_map(|i| hits.get_mut(i)?.take())
            .map(|h| ScoredDocument { document: h.document, score: h.score })
            .collect())
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        // An id Pinecone would reject cannot exist, so it is skipped like any unknown id.
        let ids: Vec<&str> = ids.iter().map(String::as_str).filter(|id| is_valid_id(id)).collect();
        for chunk in ids.chunks(MAX_BATCH_VECTORS) {
            let body = DeleteRequest { ids: chunk, namespace: &self.namespace };
            let _: IgnoredAny = self.post("/vectors/delete", &body).await?;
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
        if let Some(sparse) = self.sparse() {
            let vector = sparse.embed_query(query).await?;
            let hits = self.query(QueryVector::Sparse(&vector), k, filter, None, false).await?;
            return Ok(hits.into_iter().map(|(hit, _)| hit).collect());
        }
        let vector = self.embeddings.embed_query(query).await?;
        self.search_by_vector(&vector, k, filter).await
    }
}

/// The vector of one query.
enum QueryVector<'a> {
    Dense(&'a [f32]),
    Sparse(&'a SparseValues),
}

/// Percent-encodes query pairs.
fn encode_query(pairs: &[(&str, &str)]) -> String {
    let mut url = Url::parse("http://x/").map(|mut u| {
        u.query_pairs_mut().extend_pairs(pairs);
        u
    });
    url.as_mut().ok().and_then(|u| u.query().map(str::to_owned)).unwrap_or_default()
}

/// Turns a bare host into a URL and rejects anything but a host and port.
fn host_url(host: &str) -> Result<String> {
    let host = host.trim().trim_end_matches('/');
    let url = if host.contains("://") { host.to_owned() } else { format!("https://{host}") };
    // HttpClient checks scheme, credentials and query; only the path is left.
    let parsed =
        Url::parse(&url).map_err(|e| Error::Config(format!("the index host is not valid: {e}")))?;
    if !matches!(parsed.path(), "" | "/") {
        return Err(Error::Config("the index host must not contain a path".into()));
    }
    Ok(url)
}

/// Pinecone index names are 1 to 45 lowercase letters, digits or hyphens,
/// which also keeps them from changing the request path.
fn validate_index_name(name: &str) -> Result<()> {
    let valid = (1..=45).contains(&name.len())
        && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    if !valid {
        return Err(Error::InvalidInput(
            "index names must be 1 to 45 lowercase letters, digits or hyphens".into(),
        ));
    }
    Ok(())
}

/// Accepts only a bare DNS name: no scheme, port, path, userinfo or spaces.
fn validate_host(host: &str) -> Result<()> {
    let valid = (1..=253).contains(&host.len())
        && host.split('.').all(|label| {
            (1..=63).contains(&label.len())
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        });
    if !valid {
        return Err(Error::Parse("Pinecone described the index with an invalid host".into()));
    }
    Ok(())
}

fn check_vector(vector: &[f32]) -> Result<()> {
    // JSON has no NaN or infinity; serde_json would silently send null.
    if vector.is_empty() || !vector.iter().all(|x| x.is_finite()) {
        return Err(Error::InvalidInput("vector is empty or not finite".into()));
    }
    Ok(())
}

/// Pinecone data plane errors look like `{"code":3,"message":"..."}`, which
/// the shared client does not unwrap; show the message alone.
fn readable(error: Error) -> Error {
    match error {
        Error::Provider { provider, status, message, retryable, retry_after } => {
            let parsed = serde_json::from_str::<Value>(&message).ok();
            let message = parsed
                .as_ref()
                .and_then(|v| v.get("message")?.as_str())
                .map(str::to_owned)
                .unwrap_or(message);
            Error::Provider { provider, status, message, retryable, retry_after }
        }
        other => other,
    }
}

fn json_len(value: &impl Serialize) -> Result<usize> {
    struct Counter(usize);
    impl io::Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 += bytes.len();
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter(0);
    serde_json::to_writer(&mut counter, value)
        .map_err(|e| Error::InvalidInput(format!("request cannot be encoded: {e}")))?;
    Ok(counter.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_hosts() {
        assert_eq!(host_url("idx.svc.pinecone.io").unwrap(), "https://idx.svc.pinecone.io");
        assert_eq!(host_url("https://idx.io/").unwrap(), "https://idx.io");
        assert!(host_url("https://api.pinecone.io/indexes/x").is_err());
    }

    #[test]
    fn validates_index_names_and_hosts() {
        for good in ["a", "my-index-2", &"x".repeat(45)] {
            assert!(validate_index_name(good).is_ok(), "{good}");
        }
        for bad in ["", "My", "a/b", "../x", "a b", "a?x", "a.b", &"x".repeat(46)] {
            assert!(validate_index_name(bad).is_err(), "{bad}");
        }
        assert!(validate_host("idx-abc.svc.aped-1.pinecone.io").is_ok());
        for bad in [
            "",
            "https://idx.io",
            "idx.io/path",
            "idx.io:443",
            "user@idx.io",
            "idx .io",
            "idx.io
",
            "idx..io",
            ".idx.io",
            "-idx.io",
        ] {
            assert!(validate_host(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn rejects_plain_http_to_remote_hosts() {
        let embeddings = Arc::new(langchain_core::testing::HashEmbeddings::new(2));
        let new = |host| PineconeVectorStore::new(host, &"k".into(), embeddings.clone());
        assert!(new("http://idx.svc.pinecone.io").is_err());
        assert!(new("ftp://idx.svc.pinecone.io").is_err());
        assert!(new("http://127.0.0.1:1").is_ok());
    }

    #[test]
    fn unwraps_data_plane_errors() {
        let error = |message: &str| Error::Provider {
            provider: PROVIDER.into(),
            status: Some(400),
            message: message.into(),
            retryable: false,
            retry_after: None,
        };
        let text = readable(error(r#"{"code":3,"message":"bad dim","details":[]}"#)).to_string();
        assert!(text.contains("bad dim") && !text.contains("details"), "{text}");
        assert!(readable(error("Invalid API Key")).to_string().contains("Invalid API Key"));
    }
}
