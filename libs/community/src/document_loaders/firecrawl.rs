//! Pages scraped, crawled or mapped by Firecrawl, like `FireCrawlLoader` of
//! LangChain JS, over the Firecrawl API v1.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::common::{DEFAULT_MAX_DOCUMENTS, Polling, finish, is_simple_id, paginate, poll};

const PROVIDER: &str = "firecrawl";
const ENDPOINT: &str = "https://api.firecrawl.dev";
const KEY_VARIABLE: &str = "FIRECRAWL_API_KEY";

/// What a [`FireCrawlLoader`] asks Firecrawl for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FireCrawlMode {
    /// One page (`POST /v1/scrape`).
    Scrape,
    /// The pages reachable from the URL (`POST /v1/crawl`, then
    /// `GET /v1/crawl/{id}` until the crawl is done).
    Crawl,
    /// The URLs of a site, without their contents (`POST /v1/map`).
    Map,
}

/// Loads web pages through Firecrawl, as Markdown.
///
/// - [`FireCrawlMode::Scrape`]: one document for the URL.
/// - [`FireCrawlMode::Crawl`]: starts a crawl, checks its status with
///   growing waits (2 seconds at first, at most 30) until it is completed,
///   for at most 10 minutes and 300 checks (see
///   [`with_poll_interval`](Self::with_poll_interval),
///   [`with_timeout`](Self::with_timeout) and
///   [`with_max_polls`](Self::with_max_polls)), then streams the pages,
///   following `next` for the rest of the results. A failed or cancelled
///   crawl is an [`Error::Provider`].
/// - [`FireCrawlMode::Map`]: one document per URL of the site, whose text
///   is the URL.
///
/// The text of a page is its `markdown` (or `html` or `rawHtml` when other
/// formats were asked for); its metadata is Firecrawl's (`title`,
/// `description`, `sourceURL`, `statusCode`, …) plus `source`, the page's
/// URL. [`with_params`](Self::with_params) adds options to the request body,
/// such as `{"limit": 10}` for a crawl or `{"onlyMainContent": true}`.
///
/// The key comes from `FIRECRAWL_API_KEY`; for a self-hosted Firecrawl,
/// point [`with_config`](Self::with_config) at it (the key is then
/// optional).
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::{FireCrawlLoader, FireCrawlMode};
/// use langchain_core::BaseLoader;
///
/// let loader = FireCrawlLoader::new("https://example.com", FireCrawlMode::Crawl)?
///     .with_params(serde_json::json!({"limit": 20}))?;
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct FireCrawlLoader {
    http: HttpClient,
    base_url: String,
    url: String,
    mode: FireCrawlMode,
    params: Map<String, Value>,
    polling: Polling,
    max_documents: usize,
}

impl fmt::Debug for FireCrawlLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FireCrawlLoader")
            .field("base_url", &self.base_url)
            .field("url", &self.url)
            .field("mode", &self.mode)
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct Reply {
    #[serde(default = "yes")]
    success: bool,
    error: Option<String>,
    data: Option<Value>,
    id: Option<String>,
    #[serde(default)]
    links: Vec<Value>,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct CrawlStatus {
    status: Option<String>,
    error: Option<String>,
    #[serde(default)]
    data: Vec<Value>,
    next: Option<String>,
}

impl FireCrawlLoader {
    /// Loads `url` in `mode` from `api.firecrawl.dev`, with the key in
    /// `FIRECRAWL_API_KEY`.
    pub fn new(url: &str, mode: FireCrawlMode) -> Result<Self> {
        let key = SecretString::from_env(KEY_VARIABLE)?;
        Self::with_config(url, mode, HttpConfig::new(ENDPOINT), Some(&key))
    }

    /// Uses another endpoint or limits (`config.base_url` is the host, such
    /// as `https://api.firecrawl.dev` or a self-hosted Firecrawl) and `key`,
    /// if any.
    pub fn with_config(
        url: &str,
        mode: FireCrawlMode,
        config: HttpConfig,
        key: Option<&SecretString>,
    ) -> Result<Self> {
        let lower = url.to_ascii_lowercase();
        if !(lower.starts_with("http://") || lower.starts_with("https://")) || url.len() > 8192 {
            return Err(Error::InvalidInput("the URL to load must be http or https".into()));
        }
        let base_url = config.base_url.trim_end_matches('/').to_owned();
        let mut http = HttpClient::new(PROVIDER, config)?;
        if let Some(key) = key {
            http = http.with_secret("authorization", "Bearer ", key)?;
        }
        Ok(Self {
            http,
            base_url,
            url: url.to_owned(),
            mode,
            params: Map::new(),
            polling: Polling {
                max_polls: 300,
                ..Polling::new(Duration::from_secs(2), Duration::from_secs(600))
            },
            max_documents: DEFAULT_MAX_DOCUMENTS,
        })
    }

    /// Adds these options to the request body (a JSON object; they replace
    /// the loader's own, such as `formats`). Anything but an object is an
    /// error.
    pub fn with_params(mut self, params: Value) -> Result<Self> {
        match params {
            Value::Object(params) => {
                self.params.extend(params);
                Ok(self)
            }
            _ => Err(Error::InvalidInput("Firecrawl params must be a JSON object".into())),
        }
    }

    /// Waits `interval` before the second status check of a crawl (2
    /// seconds by default); waits then grow by half, up to 30 seconds.
    #[must_use]
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.polling.interval = interval;
        self
    }

    /// Gives up on a crawl after `timeout` (10 minutes by default).
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.polling.timeout = timeout;
        self
    }

    /// Gives up on a crawl after `max` status checks (300 by default).
    #[must_use]
    pub fn with_max_polls(mut self, max: usize) -> Self {
        self.polling.max_polls = max;
        self
    }

    /// Returns at most `max` documents (10 000 by default).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    fn body(&self, defaults: Value) -> Value {
        let mut body = match defaults {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        body.insert("url".into(), Value::String(self.url.clone()));
        body.extend(self.params.clone());
        Value::Object(body)
    }

    fn failed(message: String) -> Error {
        Error::Provider {
            provider: PROVIDER.to_owned(),
            status: None,
            message,
            retryable: false,
            retry_after: None,
        }
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Reply> {
        let reply: Reply = self.http.post_json(path, body).await?;
        if !reply.success {
            let error = reply.error.unwrap_or_else(|| "no error message".into());
            return Err(Self::failed(format!("Firecrawl failed: {error}")));
        }
        Ok(reply)
    }

    async fn scrape(&self) -> Result<Document> {
        let reply = self.post("/v1/scrape", &self.body(json!({"formats": ["markdown"]}))).await?;
        let data = reply.data.ok_or_else(|| Error::Parse("Firecrawl returned no page".into()))?;
        Ok(self.document(data))
    }

    async fn map(&self) -> Result<Vec<Document>> {
        let reply = self.post("/v1/map", &self.body(json!({}))).await?;
        Ok(reply
            .links
            .into_iter()
            .filter_map(|link| match link {
                Value::String(url) => Some(url),
                Value::Object(map) => map.get("url").and_then(Value::as_str).map(str::to_owned),
                _ => None,
            })
            .map(|url| Document::new(url.clone()).with_metadata("source", url))
            .collect())
    }

    /// Starts the crawl and waits for it; returns the first page of results
    /// and the path of the next.
    async fn crawl(&self) -> Result<(Vec<Document>, Option<String>)> {
        let body = self.body(json!({"scrapeOptions": {"formats": ["markdown"]}}));
        let reply = self.post("/v1/crawl", &body).await?;
        let id = reply.id.ok_or_else(|| Error::Parse("Firecrawl returned no crawl id".into()))?;
        if !is_simple_id(&id, 1..=128) {
            return Err(Error::Parse("Firecrawl returned an invalid crawl id".into()));
        }
        let path = format!("/v1/crawl/{id}");
        let status = poll(self.polling, "the Firecrawl crawl", || async {
            let status: CrawlStatus = self.http.get_json(&path).await?;
            match status.status.as_deref() {
                Some("completed") => Ok(Some(status)),
                Some(state @ ("failed" | "cancelled")) => {
                    let error = status.error.unwrap_or_default();
                    Err(Self::failed(format!("the Firecrawl crawl {id} {state}: {error}")))
                }
                _ => Ok(None),
            }
        })
        .await?;
        self.results(status)
    }

    fn results(&self, status: CrawlStatus) -> Result<(Vec<Document>, Option<String>)> {
        let next = match status.next {
            Some(next) => Some(self.next_path(&next)?),
            None => None,
        };
        Ok((status.data.into_iter().map(|data| self.document(data)).collect(), next))
    }

    /// The path of a `next` URL, which must be on the configured host.
    fn next_path(&self, next: &str) -> Result<String> {
        next.strip_prefix(&self.base_url)
            .filter(|path| path.starts_with("/v1/crawl/"))
            .map(str::to_owned)
            .ok_or_else(|| Error::Parse("Firecrawl returned a next page on another host".into()))
    }

    fn document(&self, data: Value) -> Document {
        let text = ["markdown", "html", "rawHtml"]
            .iter()
            .find_map(|format| data.get(*format).and_then(Value::as_str))
            .unwrap_or_default();
        let mut document = Document::new(text);
        let metadata = data.get("metadata").and_then(Value::as_object).cloned().unwrap_or_default();
        let source = ["sourceURL", "url"]
            .iter()
            .find_map(|key| metadata.get(*key).and_then(Value::as_str))
            .unwrap_or(&self.url)
            .to_owned();
        document.metadata = metadata;
        document.with_metadata("source", source)
    }
}

#[async_trait]
impl BaseLoader for FireCrawlLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let documents = match self.mode {
            FireCrawlMode::Scrape => stream::once(self.scrape()).boxed(),
            FireCrawlMode::Map => stream::once(self.map())
                .map(|result| match result {
                    Ok(documents) => stream::iter(documents.into_iter().map(Ok)).boxed(),
                    Err(error) => stream::once(async { Err(error) }).boxed(),
                })
                .flatten()
                .boxed(),
            FireCrawlMode::Crawl => paginate(move |next: Option<String>| async move {
                match next {
                    None => self.crawl().await,
                    Some(path) => {
                        let status: CrawlStatus = self.http.get_json(&path).await?;
                        self.results(status)
                    }
                }
            }),
        };
        finish(documents, self.max_documents)
    }
}
