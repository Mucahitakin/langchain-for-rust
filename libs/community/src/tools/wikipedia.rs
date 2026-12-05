//! Wikipedia lookups, like `WikipediaQueryRun` of LangChain JS, over the
//! MediaWiki Action API (`/w/api.php`): a full-text search, then the plain
//! text extract of each of the top pages.
//!
//! No key is needed.

use std::fmt;
use std::fmt::Write as _;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::common::{
    default_config, definition, limit_chars, parse_args, query_string, required, shorten, visible,
};

const PROVIDER: &str = "wikipedia";
const MAX_QUERY_CHARS: usize = 300;
const NO_RESULT: &str = "No good Wikipedia Search Result was found";

const DESCRIPTION: &str = "A tool for interacting with and fetching data from the Wikipedia API.";

/// Arguments of [`WikipediaQueryRun`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WikipediaInput {
    /// What to look up.
    pub input: String,
}

/// Searches Wikipedia and returns `Page: {title}\nSummary: {text}` for each
/// of the top 3 pages (`top_k_results`), separated by blank lines, cut to
/// 4000 characters (`max_doc_content_length`) as in LangChain.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::tools::WikipediaQueryRun;
/// use langchain_core::Tool;
/// use serde_json::json;
///
/// let tool = WikipediaQueryRun::with_language("de")?.with_top_k_results(1);
/// let text = tool.call(json!({"input": "Rust (Programmiersprache)"})).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct WikipediaQueryRun {
    definition: ToolDefinition,
    http: HttpClient,
    top_k_results: usize,
    max_doc_content_length: usize,
}

impl fmt::Debug for WikipediaQueryRun {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WikipediaQueryRun")
            .field("name", &self.definition.name)
            .field("top_k_results", &self.top_k_results)
            .field("max_doc_content_length", &self.max_doc_content_length)
            .finish_non_exhaustive()
    }
}

impl WikipediaQueryRun {
    /// The tool `wikipedia-api` for English Wikipedia.
    pub fn new() -> Result<Self> {
        Self::with_language("en")
    }

    /// The tool for the Wikipedia in `language`, such as `de` or `pt-br`
    /// (2 to 20 lowercase letters and `-`).
    pub fn with_language(language: &str) -> Result<Self> {
        let valid = (2..=20).contains(&language.len())
            && language.bytes().all(|b| b.is_ascii_lowercase() || b == b'-');
        if !valid {
            return Err(Error::Config(format!("`{language}` is not a Wikipedia language code")));
        }
        Self::with_config(default_config(format!("https://{language}.wikipedia.org/w/api.php")))
    }

    /// Uses another MediaWiki site or limits; `config.base_url` is the full
    /// URL of its `api.php`.
    pub fn with_config(config: HttpConfig) -> Result<Self> {
        Ok(Self {
            definition: definition::<WikipediaInput>("wikipedia-api", DESCRIPTION),
            http: HttpClient::new(PROVIDER, config)?,
            top_k_results: 3,
            max_doc_content_length: 4000,
        })
    }

    /// Reads the top `k` pages (1 to 10, 3 by default).
    #[must_use]
    pub fn with_top_k_results(mut self, k: usize) -> Self {
        self.top_k_results = k.clamp(1, 10);
        self
    }

    /// Cuts the returned text to `max` characters (4000 by default).
    #[must_use]
    pub fn with_max_doc_content_length(mut self, max: usize) -> Self {
        self.max_doc_content_length = max.max(1);
        self
    }

    /// Renames the tool. Names are 1 to 64 ASCII letters, digits, `_` or `-`.
    pub fn with_name(mut self, name: &str) -> Result<Self> {
        self.definition.name = name.to_owned();
        self.definition.validate()?;
        Ok(self)
    }

    /// Replaces the description the model reads.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.definition.description = description.into();
        self
    }

    async fn search(&self, query: &str) -> Result<Vec<String>> {
        let limit = self.top_k_results.to_string();
        let path = format!(
            "?{}",
            query_string(&[
                ("action", "query"),
                ("list", "search"),
                ("srsearch", query),
                ("srlimit", &limit),
                ("format", "json"),
                ("formatversion", "2"),
            ])
        );
        let reply: Value = self.http.get_json(&path).await.map_err(visible)?;
        check_error(&reply)?;
        Ok(reply
            .pointer("/query/search")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .filter_map(|hit| hit.get("title").and_then(Value::as_str).map(str::to_owned))
            .take(self.top_k_results)
            .collect())
    }

    /// The plain text of the page `title`, following redirects.
    async fn extract(&self, title: &str) -> Result<Option<String>> {
        let path = format!(
            "?{}",
            query_string(&[
                ("action", "query"),
                ("prop", "extracts"),
                ("explaintext", "1"),
                ("redirects", "1"),
                ("titles", title),
                ("format", "json"),
                ("formatversion", "2"),
            ])
        );
        let reply: Value = self.http.get_json(&path).await.map_err(visible)?;
        check_error(&reply)?;
        Ok(reply
            .pointer("/query/pages/0/extract")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_owned))
    }
}

fn check_error(reply: &Value) -> Result<()> {
    match reply.pointer("/error/info").and_then(Value::as_str) {
        Some(info) => Err(Error::Tool(format!("Wikipedia returned an error: {info}"))),
        None => Ok(()),
    }
}

#[async_trait]
impl Tool for WikipediaQueryRun {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let WikipediaInput { input } = parse_args(args)?;
        let query = shorten(required("query", &input)?, MAX_QUERY_CHARS);
        let mut text = String::new();
        for title in self.search(&query).await? {
            // Later pages would be cut anyway.
            if text.chars().count() >= self.max_doc_content_length {
                break;
            }
            if let Some(extract) = self.extract(&title).await? {
                if !text.is_empty() {
                    text.push_str("\n\n");
                }
                let _ = write!(text, "Page: {title}\nSummary: {extract}");
            }
        }
        if text.is_empty() {
            return Ok(NO_RESULT.into());
        }
        Ok(limit_chars(text, self.max_doc_content_length))
    }
}
