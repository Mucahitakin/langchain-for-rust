//! The vector store.

use std::io;
use std::ops::Range;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument};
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
}

#[derive(Serialize)]
struct Record<'a> {
    id: &'a str,
    values: &'a [f32],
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
    vector: &'a [f32],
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
    score: f32,
    #[serde(default)]
    metadata: Option<Map<String, Value>>,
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
        if k == 0 {
            return Ok(Vec::new());
        }
        check_vector(vector)?;
        let top_k = if filter.is_some() { k.saturating_mul(OVERFETCH) } else { k };
        let body = QueryRequest {
            vector,
            top_k: top_k.min(MAX_TOP_K),
            namespace: &self.namespace,
            filter: self.metadata_filter.as_ref(),
            include_metadata: true,
            include_values: false,
        };
        let response: QueryResponse = self.post("/query", &body).await?;
        let mut hits: Vec<ScoredDocument> = response
            .matches
            .into_iter()
            .map(|m| ScoredDocument {
                document: from_pinecone(m.id, m.metadata.unwrap_or_default(), &self.text_key),
                score: m.score,
            })
            .filter(|hit| filter.is_none_or(|keep| keep(&hit.document)))
            .collect();
        hits.truncate(k);
        Ok(hits)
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
            .map(|((id, metadata), values)| Record { id, values, metadata })
            .collect();
        for range in self.batches(&records)? {
            let body = UpsertRequest { vectors: &records[range], namespace: &self.namespace };
            let _: IgnoredAny = self.post("/vectors/upsert", &body).await?;
        }
        Ok(prepared.into_iter().map(|(id, _)| id).collect())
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
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.upsert(prepared, &vectors).await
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
        let vector = self.embeddings.embed_query(query).await?;
        self.search_by_vector(&vector, k, filter).await
    }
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
