//! Web search through a SearxNG instance, like `SearxngSearch` of
//! LangChain JS.
//!
//! The instance URL comes from the caller (or `SEARXNG_API_BASE` for
//! [`SearxngSearch::from_env`]); its JSON output format must be enabled
//! (`search.formats` in the instance's `settings.yml`). No key is needed. An
//! instance on another machine must use https unless
//! `allow_insecure_http` is set in the [`HttpConfig`].

use std::fmt;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, default_config, definition, limit_chars, parse_args, query_string,
    required, shorten, strip_html, to_json, tool_setters, visible,
};

const PROVIDER: &str = "searxng";
/// Environment variable read by [`SearxngSearch::from_env`].
pub const SEARXNG_API_BASE_VARIABLE: &str = "SEARXNG_API_BASE";
const MAX_QUERY_CHARS: usize = 500;
const MAX_SNIPPET_CHARS: usize = 1000;

const DESCRIPTION: &str = "A meta search engine. Useful for when you need to answer questions \
     about current events. Input should be a search query. Output is a JSON array of the query \
     results";

/// Arguments of [`SearxngSearch`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearxngInput {
    /// The search query.
    pub input: String,
}

#[derive(Serialize)]
struct Item {
    title: String,
    link: String,
    snippet: String,
}

/// Searches with a SearxNG instance and returns a JSON array of `{title,
/// link, snippet}`; when the instance has direct answers instead, those.
#[derive(Clone)]
pub struct SearxngSearch {
    definition: ToolDefinition,
    http: HttpClient,
    params: Vec<(String, String)>,
    num_results: usize,
    max_output_chars: usize,
}

impl fmt::Debug for SearxngSearch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SearxngSearch")
            .field("name", &self.definition.name)
            .field("params", &self.params)
            .field("num_results", &self.num_results)
            .finish_non_exhaustive()
    }
}

tool_setters!(SearxngSearch);

impl SearxngSearch {
    /// The tool `searxng-search` for the instance at `instance_url`, such as
    /// `https://searx.example.org`.
    pub fn new(instance_url: &str) -> Result<Self> {
        Self::with_config(default_config(instance_url.trim_end_matches('/')))
    }

    /// Reads the instance URL from `SEARXNG_API_BASE`.
    pub fn from_env() -> Result<Self> {
        let url = std::env::var(SEARXNG_API_BASE_VARIABLE)
            .ok()
            .filter(|u| !u.trim().is_empty())
            .ok_or_else(|| Error::Config(format!("{SEARXNG_API_BASE_VARIABLE} is not set")))?;
        Self::new(url.trim())
    }

    /// Uses this configuration; `config.base_url` is the instance URL.
    pub fn with_config(config: HttpConfig) -> Result<Self> {
        Ok(Self {
            definition: definition::<SearxngInput>("searxng-search", DESCRIPTION),
            http: HttpClient::new(PROVIDER, config)?.with_header("accept", "application/json")?,
            params: Vec::new(),
            num_results: 10,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }

    /// Sets a search parameter, such as `categories`, `engines`,
    /// `language`, `time_range`, `safesearch` or `pageno`. `q` and `format`
    /// cannot be set this way.
    pub fn with_param(mut self, name: &str, value: &str) -> Result<Self> {
        if matches!(name, "q" | "format") || name.is_empty() {
            return Err(Error::InvalidInput(format!("`{name}` cannot be set as a parameter")));
        }
        self.params.retain(|(n, _)| n != name);
        self.params.push((name.to_owned(), value.to_owned()));
        Ok(self)
    }

    /// Returns at most `n` results (at least 1, 10 by default).
    #[must_use]
    pub fn with_num_results(mut self, n: usize) -> Self {
        self.num_results = n.max(1);
        self
    }
}

#[async_trait]
impl Tool for SearxngSearch {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let SearxngInput { input } = parse_args(args)?;
        let query = shorten(required("query", &input)?, MAX_QUERY_CHARS);
        let mut pairs: Vec<(&str, &str)> = vec![("q", &query), ("format", "json")];
        pairs.extend(self.params.iter().map(|(n, v)| (n.as_str(), v.as_str())));
        let path = format!("/search?{}", query_string(&pairs));
        let reply: Value = self.http.get_json(&path).await.map_err(visible)?;
        let list =
            |key: &str| reply.get(key).and_then(Value::as_array).cloned().unwrap_or_default();
        let answers = list("answers");
        if !answers.is_empty() {
            return Ok(limit_chars(to_json(&answers)?, self.max_output_chars));
        }
        let items: Vec<Item> = list("results")
            .iter()
            .take(self.num_results)
            .map(|r| {
                let field = |name: &str| r.get(name).and_then(Value::as_str).unwrap_or_default();
                Item {
                    title: field("title").to_owned(),
                    link: field("url").to_owned(),
                    snippet: shorten(&strip_html(field("content")), MAX_SNIPPET_CHARS),
                }
            })
            .collect();
        if items.is_empty() {
            return Ok("No good results found.".into());
        }
        Ok(limit_chars(to_json(&items)?, self.max_output_chars))
    }
}
