//! Any Elasticsearch query as a retriever, LangChain's
//! `ElasticsearchRetriever` (`langchain-elasticsearch`).
//!
//! A body function turns the query text into the body of a `_search`
//! request on one or more indices, and each hit becomes a document: either
//! through a content field (one for all indices, or one per index), whose
//! value is taken out of `_source` and becomes the text while the whole hit
//! (`_index`, `_id`, `_score`, the rest of `_source`, …) becomes the
//! metadata, or through your own mapper.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::retrievers::Retriever;
use langchain_core::{Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value};

use crate::vectorstores::elasticsearch::{ElasticAuth, cloud_id_to_url};

const PROVIDER: &str = "elasticsearch";

/// Builds the body of the `_search` request from the query, Python's
/// `body_func`.
pub type BodyFunc = Arc<dyn Fn(&str) -> Value + Send + Sync>;

/// Turns a hit into a document, Python's `document_mapper`.
pub type DocumentMapper = Arc<dyn Fn(Map<String, Value>) -> Result<Document> + Send + Sync>;

/// How hits become documents; Python requires exactly one of
/// `content_field` and `document_mapper`.
#[derive(Clone)]
pub enum ElasticContent {
    /// The `_source` field holding the text, for every index.
    Field(String),
    /// The `_source` field holding the text, by index name.
    Fields(BTreeMap<String, String>),
    /// Your own mapping.
    Mapper(DocumentMapper),
}

impl fmt::Debug for ElasticContent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Field(field) => f.debug_tuple("Field").field(field).finish(),
            Self::Fields(fields) => f.debug_tuple("Fields").field(fields).finish(),
            Self::Mapper(_) => f.write_str("Mapper(..)"),
        }
    }
}

/// Runs the query built by a body function on one or more indices and maps
/// the hits to documents, LangChain's `ElasticsearchRetriever`.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use std::sync::Arc;
///
/// use langchain_community::retrievers::{ElasticContent, ElasticsearchRetriever};
/// use langchain_core::Retriever;
/// use serde_json::json;
///
/// let retriever = ElasticsearchRetriever::new(
///     "http://localhost:9200",
///     ["articles"],
///     Arc::new(|q: &str| json!({"query": {"match": {"text": q}}})),
///     ElasticContent::Field("text".into()),
/// )?;
/// let docs = retriever.retrieve("tokio runtime").await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ElasticsearchRetriever {
    http: HttpClient,
    index_name: Vec<String>,
    body_func: BodyFunc,
    content: ElasticContent,
}

impl fmt::Debug for ElasticsearchRetriever {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ElasticsearchRetriever")
            .field("index_name", &self.index_name)
            .field("content", &self.content)
            .finish_non_exhaustive()
    }
}

impl ElasticsearchRetriever {
    /// Connects without credentials to `es_url`, such as
    /// `http://localhost:9200`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] for an invalid URL or no index.
    pub fn new(
        es_url: &str,
        index_name: impl IntoIterator<Item = impl Into<String>>,
        body_func: BodyFunc,
        content: ElasticContent,
    ) -> Result<Self> {
        Self::with_config(HttpConfig::new(es_url), None, index_name, body_func, content)
    }

    /// Connects to an Elastic Cloud deployment by its cloud id, Python's
    /// `es_cloud_id`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] for an invalid cloud id or no index.
    pub fn cloud(
        es_cloud_id: &str,
        auth: ElasticAuth,
        index_name: impl IntoIterator<Item = impl Into<String>>,
        body_func: BodyFunc,
        content: ElasticContent,
    ) -> Result<Self> {
        let config = HttpConfig::new(cloud_id_to_url(es_cloud_id)?);
        Self::with_config(config, Some(auth), index_name, body_func, content)
    }

    /// Connects with custom timeouts, limits or retries and optional
    /// credentials (Python's `es_api_key`, or `es_user` and
    /// `es_password`).
    ///
    /// # Errors
    ///
    /// [`Error::Config`] for an invalid configuration or no index.
    pub fn with_config(
        config: HttpConfig,
        auth: Option<ElasticAuth>,
        index_name: impl IntoIterator<Item = impl Into<String>>,
        body_func: BodyFunc,
        content: ElasticContent,
    ) -> Result<Self> {
        let index_name: Vec<String> = index_name.into_iter().map(Into::into).collect();
        if index_name.is_empty() || index_name.iter().any(|i| i.is_empty() || i.contains('/')) {
            return Err(Error::Config("give one or more index names".into()));
        }
        let mut http = HttpClient::new(PROVIDER, config)?;
        match &auth {
            Some(ElasticAuth::ApiKey(key)) => {
                http = http.with_secret("authorization", "ApiKey ", key)?;
            }
            Some(ElasticAuth::Bearer(token)) => {
                http = http.with_secret("authorization", "Bearer ", token)?;
            }
            Some(ElasticAuth::Basic { username, password }) => {
                let credentials = SecretString::new(base64(
                    format!("{username}:{}", password.expose()).as_bytes(),
                ));
                http = http
                    .with_secret("authorization", "Basic ", &credentials)?
                    .with_redacted(password);
            }
            None => {}
        }
        Ok(Self { http, index_name, body_func, content })
    }

    fn to_document(&self, hit: Map<String, Value>) -> Result<Document> {
        let field = match &self.content {
            ElasticContent::Mapper(mapper) => return mapper(hit),
            ElasticContent::Field(field) => field,
            ElasticContent::Fields(fields) => {
                let index = hit.get("_index").and_then(Value::as_str).unwrap_or_default();
                fields.get(index).ok_or_else(|| {
                    Error::Parse(format!("no content field is set for the index `{index}`"))
                })?
            }
        };
        let mut hit = hit;
        let content = hit
            .get_mut("_source")
            .and_then(Value::as_object_mut)
            .and_then(|source| source.remove(field.as_str()));
        let Some(Value::String(content)) = content else {
            return Err(Error::Parse(format!("a hit has no text in `_source.{field}`")));
        };
        let mut document = Document::new(content);
        document.metadata = hit;
        Ok(document)
    }
}

#[async_trait]
impl Retriever for ElasticsearchRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let body = (self.body_func)(query);
        let path = format!("/{}/_search", self.index_name.join(","));
        let reply: Value = self.http.post_json(&path, &body).await?;
        let hits = reply.pointer("/hits/hits").and_then(Value::as_array);
        hits.map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(|hit| match hit {
                Value::Object(hit) => self.to_document(hit.clone()),
                _ => Err(Error::Parse("a hit is not an object".into())),
            })
            .collect()
    }
}

/// Standard base64 with padding.
fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}
