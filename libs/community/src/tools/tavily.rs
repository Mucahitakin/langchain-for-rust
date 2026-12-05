//! Tavily search and extract tools, like `TavilySearch` and `TavilyExtract`
//! of `@langchain/tavily`.
//!
//! Both use the client of
//! [`TavilySearchApiRetriever`](crate::retrievers::TavilySearchApiRetriever):
//! the key (`TAVILY_API_KEY` for `from_env`) is sent as a bearer token and
//! removed from errors. Both return Tavily's JSON reply.

use std::fmt;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, default_config, definition, limit_chars, parse_args, required,
    to_json, tool_setters, visible,
};
use crate::retrievers::tavily::{ENDPOINT, TAVILY_API_KEY_VARIABLE, client};

/// Most results Tavily returns.
const MAX_RESULTS: usize = 20;
/// Most URLs one extract call accepts.
const MAX_URLS: usize = 20;

const SEARCH_DESCRIPTION: &str = "A search engine optimized for comprehensive, accurate, and \
     trusted results. Useful for when you need to answer questions about current events. It not \
     only retrieves URLs and snippets, but offers advanced search depths, domain management, time \
     range filters, and image search, this tool delivers real-time, accurate, and \
     citation-backed results. Input should be a search query.";

const EXTRACT_DESCRIPTION: &str = "Extracts comprehensive content from web pages based on \
     provided URLs. This tool retrieves raw text of a web page, with an option to include images. \
     It is particularly useful when you need detailed content from specific URLs.";

/// How thoroughly Tavily searches or extracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TavilyDepth {
    /// Quick, one credit.
    #[default]
    Basic,
    /// Deeper, more relevant content, more credits.
    Advanced,
}

/// Kinds of sources Tavily searches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TavilyTopic {
    /// The whole web.
    General,
    /// News sources.
    News,
    /// Financial sources.
    Finance,
}

/// How recent results must be.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TavilyTimeRange {
    /// The last day.
    Day,
    /// The last week.
    Week,
    /// The last month.
    Month,
    /// The last year.
    Year,
}

/// Arguments of [`TavilySearch`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TavilySearchInput {
    /// Search query to look up.
    pub query: String,
    /// Domains to restrict the search to.
    #[serde(default)]
    pub include_domains: Option<Vec<String>>,
    /// Domains to leave out of the results.
    #[serde(default)]
    pub exclude_domains: Option<Vec<String>>,
    /// `basic` (fast) or `advanced` (more thorough).
    #[serde(default)]
    pub search_depth: Option<TavilyDepth>,
    /// Whether to include related images.
    #[serde(default)]
    pub include_images: Option<bool>,
    /// Only results from the last `day`, `week`, `month` or `year`.
    #[serde(default)]
    pub time_range: Option<TavilyTimeRange>,
    /// `general`, `news` or `finance`.
    #[serde(default)]
    pub topic: Option<TavilyTopic>,
}

/// Searches the web with Tavily's `/search` endpoint and returns the JSON
/// reply (`query`, `results` with `title`, `url`, `content`, `score`, and
/// `answer` or `images` when asked for). The model may narrow the search
/// with domains, depth, topic and time range.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::tools::TavilySearch;
/// use langchain_core::Tool;
/// use serde_json::json;
///
/// let tool = TavilySearch::from_env()?.with_max_results(3);
/// let text = tool.call(json!({"query": "latest Rust release"})).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct TavilySearch {
    definition: ToolDefinition,
    http: HttpClient,
    max_results: usize,
    include_answer: bool,
    include_raw_content: bool,
    max_output_chars: usize,
}

impl fmt::Debug for TavilySearch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TavilySearch")
            .field("name", &self.definition.name)
            .field("max_results", &self.max_results)
            .field("include_answer", &self.include_answer)
            .field("include_raw_content", &self.include_raw_content)
            .finish_non_exhaustive()
    }
}

tool_setters!(TavilySearch);

impl TavilySearch {
    /// The tool `tavily_search`, with this key, returning up to 5 results.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `TAVILY_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(TAVILY_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            definition: definition::<TavilySearchInput>("tavily_search", SEARCH_DESCRIPTION),
            http: client(api_key, config)?,
            max_results: 5,
            include_answer: false,
            include_raw_content: false,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }

    /// Returns at most `k` results (1 to 20).
    #[must_use]
    pub fn with_max_results(mut self, k: usize) -> Self {
        self.max_results = k.clamp(1, MAX_RESULTS);
        self
    }

    /// Asks Tavily for a generated answer as well.
    #[must_use]
    pub fn with_include_answer(mut self, include: bool) -> Self {
        self.include_answer = include;
        self
    }

    /// Asks for the cleaned text of each page as well.
    #[must_use]
    pub fn with_include_raw_content(mut self, include: bool) -> Self {
        self.include_raw_content = include;
        self
    }
}

#[async_trait]
impl Tool for TavilySearch {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: TavilySearchInput = parse_args(args)?;
        let query = required("query", &input.query)?;
        let mut body = json!({
            "query": query,
            "max_results": self.max_results,
            "search_depth": input.search_depth.unwrap_or_default(),
            "include_answer": self.include_answer,
            "include_raw_content": self.include_raw_content,
            "include_images": input.include_images.unwrap_or(false),
        });
        let extra = [
            ("include_domains", input.include_domains.map(|d| json!(d))),
            ("exclude_domains", input.exclude_domains.map(|d| json!(d))),
            ("time_range", input.time_range.map(|t| json!(t))),
            ("topic", input.topic.map(|t| json!(t))),
        ];
        if let Some(object) = body.as_object_mut() {
            for (name, value) in extra {
                if let Some(value) = value {
                    object.insert(name.into(), value);
                }
            }
        }
        let reply: Value = self.http.post_json("/search", &body).await.map_err(visible)?;
        let empty = reply.get("results").and_then(Value::as_array).is_none_or(Vec::is_empty);
        if empty && reply.get("answer").is_none_or(Value::is_null) {
            return Ok(format!(
                "No search results found for '{query}'. Try a less specific query, or remove \
                 the domain, topic or time range restrictions."
            ));
        }
        Ok(limit_chars(to_json(&reply)?, self.max_output_chars))
    }
}

/// Arguments of [`TavilyExtract`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TavilyExtractInput {
    /// The URLs to extract content from (1 to 20, http or https).
    pub urls: Vec<String>,
    /// `basic`, or `advanced` for tables and embedded content.
    #[serde(default)]
    pub extract_depth: Option<TavilyDepth>,
    /// Whether to include the images of the pages.
    #[serde(default)]
    pub include_images: Option<bool>,
}

/// Extracts the content of web pages with Tavily's `/extract` endpoint and
/// returns the JSON reply (`results` with `url` and `raw_content`, and
/// `failed_results`).
#[derive(Clone)]
pub struct TavilyExtract {
    definition: ToolDefinition,
    http: HttpClient,
    max_output_chars: usize,
}

impl fmt::Debug for TavilyExtract {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TavilyExtract").field("name", &self.definition.name).finish_non_exhaustive()
    }
}

tool_setters!(TavilyExtract);

impl TavilyExtract {
    /// The tool `tavily_extract`, with this key.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `TAVILY_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(TAVILY_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            definition: definition::<TavilyExtractInput>("tavily_extract", EXTRACT_DESCRIPTION),
            http: client(api_key, config)?,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }
}

#[async_trait]
impl Tool for TavilyExtract {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: TavilyExtractInput = parse_args(args)?;
        if input.urls.is_empty() || input.urls.len() > MAX_URLS {
            return Err(Error::InvalidInput(format!("give 1 to {MAX_URLS} URLs")));
        }
        for url in &input.urls {
            let lower = url.trim().to_ascii_lowercase();
            if !(lower.starts_with("https://") || lower.starts_with("http://")) {
                return Err(Error::InvalidInput("every URL must start with http(s)://".into()));
            }
        }
        let body = json!({
            "urls": input.urls,
            "extract_depth": input.extract_depth.unwrap_or_default(),
            "include_images": input.include_images.unwrap_or(false),
        });
        let reply: Value = self.http.post_json("/extract", &body).await.map_err(visible)?;
        Ok(limit_chars(to_json(&reply)?, self.max_output_chars))
    }
}
