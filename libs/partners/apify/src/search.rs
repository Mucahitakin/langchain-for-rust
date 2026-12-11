//! Python's `ApifyCrawlLoader` and `ApifySearchRetriever`.

use std::fmt;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::retrievers::Retriever;
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::HttpConfig;
use serde_json::{Map, Value, json};

use crate::tools_client::{
    DEFAULT_CRAWLER_TYPE, DEFAULT_MAX_CRAWL_DEPTH, DEFAULT_MAX_CRAWL_PAGES,
    DEFAULT_RAG_MAX_RESULTS, DEFAULT_RUN_TIMEOUT_SECS, RAG_MAX_RESULTS_CAP, ToolsClient,
    crawl_website_call, extract_content, extract_source, get_or_empty, rag_web_search_call,
    safe_title,
};
use crate::{API_URL, token_from_env};

/// The crawler engines of the Website Content Crawler.
const CRAWLER_TYPES: [&str; 3] = ["cheerio", "playwright:adaptive", "playwright:firefox"];

fn document(content: Value, metadata: Map<String, Value>) -> Result<Document> {
    let Value::String(page_content) = content else {
        return Err(Error::Value(format!(
            "page_content of an Apify item must be a string, got {content}"
        )));
    };
    Ok(Document { id: None, page_content, metadata })
}

/// Crawls a website with the Website Content Crawler and loads each page as
/// a document, like Python's `ApifyCrawlLoader`.
///
/// Metadata: `source` (the page URL), `title` and `crawl_depth`.
#[derive(Clone)]
pub struct ApifyCrawlLoader {
    client: ToolsClient,
    url: String,
    max_crawl_pages: u32,
    max_crawl_depth: u32,
    crawler_type: String,
    timeout_secs: u64,
}

impl fmt::Debug for ApifyCrawlLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApifyCrawlLoader")
            .field("url", &self.url)
            .field("max_crawl_pages", &self.max_crawl_pages)
            .field("max_crawl_depth", &self.max_crawl_depth)
            .field("crawler_type", &self.crawler_type)
            .field("timeout_secs", &self.timeout_secs)
            .finish_non_exhaustive()
    }
}

impl ApifyCrawlLoader {
    /// A loader of `url` with this token: 10 pages, depth 1, `cheerio`,
    /// 300 seconds, as in Python.
    pub fn new(url: impl Into<String>, token: &SecretString) -> Result<Self> {
        Self::with_config(url, token, HttpConfig::new(API_URL))
    }

    /// Reads the token from `APIFY_TOKEN` (or `APIFY_API_TOKEN`).
    pub fn from_env(url: impl Into<String>) -> Result<Self> {
        Self::new(url, &token_from_env()?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(
        url: impl Into<String>,
        token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        Ok(Self {
            client: ToolsClient::new(token, config, None)?,
            url: url.into(),
            max_crawl_pages: u32::try_from(DEFAULT_MAX_CRAWL_PAGES).unwrap_or(10),
            max_crawl_depth: u32::try_from(DEFAULT_MAX_CRAWL_DEPTH).unwrap_or(1),
            crawler_type: DEFAULT_CRAWLER_TYPE.into(),
            timeout_secs: u64::try_from(DEFAULT_RUN_TIMEOUT_SECS).unwrap_or(300),
        })
    }

    /// Most pages to crawl (and documents to load).
    #[must_use]
    pub fn with_max_crawl_pages(mut self, pages: u32) -> Self {
        self.max_crawl_pages = pages;
        self
    }

    /// Most link-follow depth from the start URL.
    #[must_use]
    pub fn with_max_crawl_depth(mut self, depth: u32) -> Self {
        self.max_crawl_depth = depth;
        self
    }

    /// The crawler engine: `cheerio`, `playwright:adaptive` or
    /// `playwright:firefox`.
    pub fn with_crawler_type(mut self, crawler_type: &str) -> Result<Self> {
        if !CRAWLER_TYPES.contains(&crawler_type) {
            return Err(Error::InvalidInput(format!(
                "crawler_type must be one of {CRAWLER_TYPES:?}, got {crawler_type:?}"
            )));
        }
        self.crawler_type = crawler_type.into();
        Ok(self)
    }

    /// Most time the run may take, in seconds.
    #[must_use]
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }

    /// Most the run may cost, in USD; must be positive and finite.
    pub fn with_max_total_charge_usd(mut self, limit: f64) -> Result<Self> {
        crate::client::charge_limit(Some(limit))?;
        self.client.max_total_charge_usd = Some(limit);
        Ok(self)
    }

    async fn documents(&self) -> Result<Vec<Document>> {
        let call = crawl_website_call(
            &self.url,
            i64::from(self.max_crawl_pages),
            i64::from(self.max_crawl_depth),
            &self.crawler_type,
            i64::try_from(self.timeout_secs).unwrap_or(i64::MAX),
        );
        let (_, items) = self.client.run_call(&call).await?;
        items
            .iter()
            .filter(|item| item.is_object())
            .map(|item| {
                let depth = match item.get("crawl") {
                    Some(Value::Object(crawl)) => crawl.get("depth").cloned().unwrap_or(json!(0)),
                    _ => json!(0),
                };
                let mut metadata = Map::new();
                metadata.insert("source".into(), get_or_empty(item, "url"));
                metadata.insert("title".into(), safe_title(item));
                metadata.insert("crawl_depth".into(), depth);
                document(extract_content(item), metadata)
            })
            .collect()
    }
}

#[async_trait]
impl BaseLoader for ApifyCrawlLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        self.documents().await
    }

    /// Runs the crawl, then yields its pages.
    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        stream::once(self.documents())
            .flat_map(|result| match result {
                Ok(documents) => stream::iter(documents.into_iter().map(Ok)).boxed(),
                Err(error) => stream::iter([Err(error)]).boxed(),
            })
            .boxed()
    }
}

/// Searches the web with the RAG Web Browser Actor and returns the pages as
/// documents, like Python's `ApifySearchRetriever`.
///
/// Metadata: `source` and `title`.
#[derive(Clone)]
pub struct ApifySearchRetriever {
    client: ToolsClient,
    max_results: i64,
    timeout_secs: i64,
}

impl fmt::Debug for ApifySearchRetriever {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApifySearchRetriever")
            .field("max_results", &self.max_results)
            .field("timeout_secs", &self.timeout_secs)
            .finish_non_exhaustive()
    }
}

impl ApifySearchRetriever {
    /// A retriever with this token: 5 results, 300 seconds, as in Python.
    pub fn new(token: &SecretString) -> Result<Self> {
        Self::with_config(token, HttpConfig::new(API_URL))
    }

    /// Reads the token from `APIFY_TOKEN` (or `APIFY_API_TOKEN`).
    pub fn from_env() -> Result<Self> {
        Self::new(&token_from_env()?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(token: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            client: ToolsClient::new(token, config, None)?,
            max_results: DEFAULT_RAG_MAX_RESULTS,
            timeout_secs: DEFAULT_RUN_TIMEOUT_SECS,
        })
    }

    /// Most documents to return; clamped to 1 to 100 when searching.
    #[must_use]
    pub fn with_max_results(mut self, max_results: i64) -> Self {
        self.max_results = max_results;
        self
    }

    /// Most time the run may take, in seconds.
    #[must_use]
    pub fn with_timeout_secs(mut self, timeout_secs: i64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }

    /// Most each run may cost, in USD; must be positive and finite.
    pub fn with_max_total_charge_usd(mut self, limit: f64) -> Result<Self> {
        crate::client::charge_limit(Some(limit))?;
        self.client.max_total_charge_usd = Some(limit);
        Ok(self)
    }
}

#[async_trait]
impl Retriever for ApifySearchRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let max = self.max_results.clamp(1, RAG_MAX_RESULTS_CAP);
        let (_, items) =
            self.client.run_call(&rag_web_search_call(query, max, self.timeout_secs)).await?;
        items
            .iter()
            .map(|item| {
                let mut metadata = Map::new();
                metadata.insert("source".into(), extract_source(item));
                metadata.insert("title".into(), safe_title(item));
                document(extract_content(item), metadata)
            })
            .collect()
    }
}
