//! Brave web search, like `BraveSearch` of LangChain JS, over the Brave
//! Web Search API (`/res/v1/web/search`).
//!
//! The subscription key (`BRAVE_SEARCH_API_KEY` for
//! [`BraveSearch::from_env`]) is sent in the `X-Subscription-Token` header
//! and removed from errors.

use std::fmt;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, default_config, definition, limit_chars, parse_args, query_string,
    required, shorten, strip_html, to_json, tool_setters, visible,
};

const PROVIDER: &str = "brave_search";
const ENDPOINT: &str = "https://api.search.brave.com";
/// Environment variable read by [`BraveSearch::from_env`].
pub const BRAVE_SEARCH_API_KEY_VARIABLE: &str = "BRAVE_SEARCH_API_KEY";
/// Most results the API returns per request.
const MAX_COUNT: usize = 20;
const MAX_QUERY_CHARS: usize = 400;

const DESCRIPTION: &str = "a search engine. useful for when you need to answer questions about \
     current events. input should be a search query.";

/// Arguments of [`BraveSearch`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BraveSearchInput {
    /// The search query.
    pub input: String,
}

#[derive(Serialize)]
struct Item {
    title: String,
    link: String,
    snippet: String,
}

/// Searches the web with Brave and returns a JSON array of `{title, link,
/// snippet}`.
#[derive(Clone)]
pub struct BraveSearch {
    definition: ToolDefinition,
    http: HttpClient,
    count: usize,
    max_output_chars: usize,
}

impl fmt::Debug for BraveSearch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BraveSearch")
            .field("name", &self.definition.name)
            .field("count", &self.count)
            .finish_non_exhaustive()
    }
}

tool_setters!(BraveSearch);

impl BraveSearch {
    /// The tool `brave-search` with this subscription key.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `BRAVE_SEARCH_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(BRAVE_SEARCH_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        let http = HttpClient::new(PROVIDER, config)?
            .with_header("accept", "application/json")?
            .with_secret("x-subscription-token", "", api_key)?;
        Ok(Self {
            definition: definition::<BraveSearchInput>("brave-search", DESCRIPTION),
            http,
            count: 10,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }

    /// Returns at most `count` results (1 to 20, 10 by default).
    #[must_use]
    pub fn with_count(mut self, count: usize) -> Self {
        self.count = count.clamp(1, MAX_COUNT);
        self
    }
}

#[async_trait]
impl Tool for BraveSearch {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let BraveSearchInput { input } = parse_args(args)?;
        let query = shorten(required("query", &input)?, MAX_QUERY_CHARS);
        let count = self.count.to_string();
        let path =
            format!("/res/v1/web/search?{}", query_string(&[("q", &query), ("count", &count)]));
        let reply: Value = self.http.get_json(&path).await.map_err(visible)?;
        let items: Vec<Item> = reply
            .pointer("/web/results")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(|r| Item {
                title: strip_html(r.get("title").and_then(Value::as_str).unwrap_or_default()),
                link: r.get("url").and_then(Value::as_str).unwrap_or_default().to_owned(),
                snippet: strip_html(
                    r.get("description").and_then(Value::as_str).unwrap_or_default(),
                ),
            })
            .collect();
        if items.is_empty() {
            return Ok("No good Brave Search result was found".into());
        }
        Ok(limit_chars(to_json(&items)?, self.max_output_chars))
    }
}
