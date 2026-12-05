//! Web search results from Tavily, like `TavilySearchAPIRetriever` of
//! LangChain JS.

use std::fmt;

use async_trait::async_trait;
use langchain_core::retrievers::Retriever;
use langchain_core::{Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const PROVIDER: &str = "tavily";
pub(crate) const ENDPOINT: &str = "https://api.tavily.com";
/// Environment variable read by [`TavilySearchApiRetriever::from_env`].
pub const TAVILY_API_KEY_VARIABLE: &str = "TAVILY_API_KEY";
/// Most results Tavily returns.
const MAX_RESULTS: usize = 20;

/// How thoroughly Tavily searches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TavilySearchDepth {
    /// Quick search, one credit.
    #[default]
    Basic,
    /// Deeper search with more relevant snippets, two credits.
    Advanced,
}

/// Searches the web with Tavily's `/search` endpoint and returns one
/// document per result: the snippet (or the page text, with
/// [`with_raw_content`](Self::with_raw_content)) as content, with metadata
/// `title`, `source` (the URL) and `score`. With
/// [`with_answer`](Self::with_answer), Tavily's generated answer comes last
/// as a document titled `Suggested Answer`.
///
/// The API key (`TAVILY_API_KEY` for [`from_env`](Self::from_env)) is sent
/// as a bearer token and removed from errors.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::retrievers::{TavilySearchApiRetriever, TavilySearchDepth};
/// use langchain_core::Retriever;
///
/// let retriever = TavilySearchApiRetriever::from_env()?
///     .with_max_results(5)
///     .with_search_depth(TavilySearchDepth::Advanced)
///     .with_include_domains(["docs.rs"]);
/// let results = retriever.retrieve("tokio select macro").await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct TavilySearchApiRetriever {
    http: HttpClient,
    options: Options,
}

#[derive(Debug, Clone, Serialize)]
struct Options {
    max_results: usize,
    search_depth: TavilySearchDepth,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    include_domains: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    exclude_domains: Vec<String>,
    include_answer: bool,
    include_raw_content: bool,
    include_images: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    topic: Option<String>,
}

impl fmt::Debug for TavilySearchApiRetriever {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TavilySearchApiRetriever").field("options", &self.options).finish()
    }
}

impl TavilySearchApiRetriever {
    /// A retriever with this API key, returning up to 10 results.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, HttpConfig::new(ENDPOINT))
    }

    /// Reads the key from `TAVILY_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(TAVILY_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        let http = client(api_key, config)?;
        let options = Options {
            max_results: 10,
            search_depth: TavilySearchDepth::Basic,
            include_domains: Vec::new(),
            exclude_domains: Vec::new(),
            include_answer: false,
            include_raw_content: false,
            include_images: false,
            topic: None,
        };
        Ok(Self { http, options })
    }

    /// Returns at most `k` results (0 to 20), like `k` in LangChain JS.
    #[must_use]
    pub fn with_max_results(mut self, k: usize) -> Self {
        self.options.max_results = k.min(MAX_RESULTS);
        self
    }

    /// Sets the search depth.
    #[must_use]
    pub fn with_search_depth(mut self, depth: TavilySearchDepth) -> Self {
        self.options.search_depth = depth;
        self
    }

    /// Only searches these domains.
    #[must_use]
    pub fn with_include_domains<S: Into<String>>(
        mut self,
        domains: impl IntoIterator<Item = S>,
    ) -> Self {
        self.options.include_domains = domains.into_iter().map(Into::into).collect();
        self
    }

    /// Never returns results from these domains.
    #[must_use]
    pub fn with_exclude_domains<S: Into<String>>(
        mut self,
        domains: impl IntoIterator<Item = S>,
    ) -> Self {
        self.options.exclude_domains = domains.into_iter().map(Into::into).collect();
        self
    }

    /// Adds Tavily's generated answer as a last document.
    #[must_use]
    pub fn with_answer(mut self, include: bool) -> Self {
        self.options.include_answer = include;
        self
    }

    /// Uses the cleaned page text as content instead of the snippet, where
    /// Tavily has it.
    #[must_use]
    pub fn with_raw_content(mut self, include: bool) -> Self {
        self.options.include_raw_content = include;
        self
    }

    /// Asks for related images, added to each document's metadata as
    /// `images`.
    #[must_use]
    pub fn with_images(mut self, include: bool) -> Self {
        self.options.include_images = include;
        self
    }

    /// Sets the topic, such as `general` or `news`.
    #[must_use]
    pub fn with_topic(mut self, topic: impl Into<String>) -> Self {
        self.options.topic = Some(topic.into());
        self
    }
}

/// The client of the Tavily API, shared with the Tavily tools: the key is
/// sent as a bearer token and removed from errors.
pub(crate) fn client(api_key: &SecretString, config: HttpConfig) -> Result<HttpClient> {
    HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", api_key)
}

#[derive(Deserialize)]
struct Reply {
    #[serde(default)]
    results: Vec<SearchResult>,
    answer: Option<String>,
    #[serde(default)]
    images: Vec<Value>,
}

#[derive(Deserialize)]
struct SearchResult {
    #[serde(default)]
    title: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    content: String,
    raw_content: Option<String>,
    score: Option<f64>,
}

#[async_trait]
impl Retriever for TavilySearchApiRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        if query.trim().is_empty() {
            return Err(Error::InvalidInput("the Tavily query is empty".into()));
        }
        let mut body = serde_json::to_value(&self.options)
            .map_err(|e| Error::InvalidInput(format!("request cannot be encoded: {e}")))?;
        if let Some(object) = body.as_object_mut() {
            object.insert("query".into(), json!(query));
        }
        let reply: Reply = self.http.post_json("/search", &body).await?;
        let mut documents = Vec::with_capacity(reply.results.len() + 1);
        for result in reply.results.into_iter().take(self.options.max_results) {
            let content = match result.raw_content {
                Some(raw) if self.options.include_raw_content && !raw.is_empty() => raw,
                _ => result.content,
            };
            let mut document = Document::new(content)
                .with_metadata("title", result.title)
                .with_metadata("source", result.url);
            if let Some(score) = result.score {
                document = document.with_metadata("score", score);
            }
            if !reply.images.is_empty() {
                document = document.with_metadata("images", reply.images.clone());
            }
            documents.push(document);
        }
        if self.options.include_answer
            && let Some(answer) = reply.answer.filter(|a| !a.is_empty())
        {
            documents.push(
                Document::new(answer)
                    .with_metadata("title", "Suggested Answer")
                    .with_metadata("source", "https://tavily.com/"),
            );
        }
        Ok(documents)
    }
}
