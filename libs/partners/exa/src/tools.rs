//! The Exa search tools, like Python's `ExaSearchResults` and
//! `ExaFindSimilarResults`.

use std::fmt;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result, SecretString};
use langchain_http::HttpConfig;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::BASE_URL;
use crate::client::{ExaClient, body};
use crate::format::format_response;

const SEARCH_DESCRIPTION: &str = "Exa Search, one of the best web search APIs built for AI. \
     Input should be an Exa-optimized query. Output is a JSON array of the query results";

const FIND_SIMILAR_DESCRIPTION: &str = "A wrapper around Exa Find Similar. Input should be an \
     Exa-optimized query. Output is a JSON array of the query results";

/// `true`/`false`, or an object of options.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ContentOption {
    /// On or off.
    Flag(bool),
    /// Options, such as `{"max_characters": 1000}` for text,
    /// `{"num_sentences": 3}` for highlights or `{"query": "..."}` for a
    /// summary.
    Options(Map<String, Value>),
}

impl ContentOption {
    fn to_value(&self) -> Value {
        match self {
            Self::Flag(flag) => Value::Bool(*flag),
            Self::Options(options) => Value::Object(options.clone()),
        }
    }
}

/// Whether pages missing from the index are crawled live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Livecrawl {
    /// Always crawl.
    Always,
    /// Crawl when the index has no content.
    Fallback,
    /// Never crawl.
    Never,
}

impl Livecrawl {
    /// The value sent to Exa.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Always => "always",
            Self::Fallback => "fallback",
            Self::Never => "never",
        }
    }
}

/// The type of an Exa search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SearchType {
    /// Exa picks.
    Auto,
    /// Deeper, slower search.
    Deep,
    /// Faster search.
    Fast,
}

/// Arguments of [`ExaSearchResults`], those of the Python tool.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExaSearchInput {
    /// The search query.
    pub query: String,
    /// The number of search results to return (1 to 100). Default: 10
    #[serde(default = "default_num_results")]
    pub num_results: u32,
    /// How to set the page content of the results. Can be True or a dict with
    /// options like max_characters.
    #[serde(default)]
    pub text_contents_options: Option<ContentOption>,
    /// Whether to include highlights in the results.
    #[serde(default)]
    pub highlights: Option<ContentOption>,
    /// A list of domains to include in the search.
    #[serde(default)]
    pub include_domains: Option<Vec<String>>,
    /// A list of domains to exclude from the search.
    #[serde(default)]
    pub exclude_domains: Option<Vec<String>>,
    /// The start date for the crawl (in YYYY-MM-DD format).
    #[serde(default)]
    pub start_crawl_date: Option<String>,
    /// The end date for the crawl (in YYYY-MM-DD format).
    #[serde(default)]
    pub end_crawl_date: Option<String>,
    /// The start date for when the document was published (in YYYY-MM-DD
    /// format).
    #[serde(default)]
    pub start_published_date: Option<String>,
    /// The end date for when the document was published (in YYYY-MM-DD
    /// format).
    #[serde(default)]
    pub end_published_date: Option<String>,
    /// Whether to use autoprompt for the search.
    #[serde(default)]
    pub use_autoprompt: Option<bool>,
    /// Option to crawl live webpages if content is not in the index. Options:
    /// "always", "fallback", "never"
    #[serde(default)]
    pub livecrawl: Option<Livecrawl>,
    /// Whether to include a summary of the content. Can be a boolean or a dict
    /// with a custom query.
    #[serde(default)]
    pub summary: Option<ContentOption>,
    /// The type of search, 'auto', 'deep', or 'fast'.
    #[serde(default, rename = "type")]
    pub search_type: Option<SearchType>,
}

/// Arguments of [`ExaFindSimilarResults`], those of the Python tool.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExaFindSimilarInput {
    /// The URL to find similar pages for.
    pub url: String,
    /// The number of search results to return (1 to 100). Default: 10
    #[serde(default = "default_num_results")]
    pub num_results: u32,
    /// How to set the page content of the results. Can be True or a dict with
    /// options like max_characters.
    #[serde(default)]
    pub text_contents_options: Option<ContentOption>,
    /// Whether to include highlights in the results.
    #[serde(default)]
    pub highlights: Option<ContentOption>,
    /// A list of domains to include in the search.
    #[serde(default)]
    pub include_domains: Option<Vec<String>>,
    /// A list of domains to exclude from the search.
    #[serde(default)]
    pub exclude_domains: Option<Vec<String>>,
    /// The start date for the crawl (in YYYY-MM-DD format).
    #[serde(default)]
    pub start_crawl_date: Option<String>,
    /// The end date for the crawl (in YYYY-MM-DD format).
    #[serde(default)]
    pub end_crawl_date: Option<String>,
    /// The start date for when the document was published (in YYYY-MM-DD
    /// format).
    #[serde(default)]
    pub start_published_date: Option<String>,
    /// The end date for when the document was published (in YYYY-MM-DD
    /// format).
    #[serde(default)]
    pub end_published_date: Option<String>,
    /// If `True`, exclude pages from the same domain as the source URL.
    #[serde(default)]
    pub exclude_source_domain: Option<bool>,
    /// Filter for similar pages by category.
    #[serde(default)]
    pub category: Option<String>,
    /// Option to crawl live webpages if content is not in the index. Options:
    /// "always", "fallback", "never"
    #[serde(default)]
    pub livecrawl: Option<Livecrawl>,
    /// Whether to include a summary of the content. Can be a boolean or a dict
    /// with a custom query.
    #[serde(default)]
    pub summary: Option<ContentOption>,
}

fn default_num_results() -> u32 {
    10
}

/// Checks that an option is `true`, `false` or an object.
pub(crate) fn bool_or_object(what: &str, value: Value) -> Result<Value> {
    if value.is_boolean() || value.is_object() {
        Ok(value)
    } else {
        Err(Error::InvalidInput(format!("{what} must be a boolean or an object of options")))
    }
}

fn content(option: Option<&ContentOption>) -> Option<Value> {
    option.map(ContentOption::to_value)
}

fn strings(list: Option<&Vec<String>>) -> Option<Value> {
    list.map(|items| json!(items))
}

fn text(value: Option<&String>) -> Option<Value> {
    value.map(|v| json!(v))
}

macro_rules! exa_tool {
    ($ty:ident) => {
        impl fmt::Debug for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($ty))
                    .field("name", &self.definition.name)
                    .finish_non_exhaustive()
            }
        }

        impl $ty {
            /// Reads the key from `EXA_API_KEY` (and the endpoint from
            /// `EXA_BASE_URL`, when set).
            pub fn from_env() -> Result<Self> {
                let (key, config) = ExaClient::env()?;
                Self::with_config(&key, config)
            }

            /// The tool with this key.
            pub fn new(api_key: &SecretString) -> Result<Self> {
                Self::with_config(api_key, HttpConfig::new(BASE_URL))
            }

            /// Renames the tool. Names are 1 to 64 ASCII letters, digits, `_`
            /// or `-`.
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

            /// Cuts the text returned to the model to `max` characters;
            /// unbounded by default, as in Python.
            #[must_use]
            pub fn with_max_output_chars(mut self, max: usize) -> Self {
                self.max_output_chars = Some(max.max(1));
                self
            }

            fn output(&self, reply: &Value) -> String {
                let mut text = format_response(reply);
                if let Some(max) = self.max_output_chars
                    && let Some((end, _)) = text.char_indices().nth(max)
                {
                    text.truncate(end);
                    text.push_str("\n[output truncated]");
                }
                text
            }
        }
    };
}

/// Searches the web with Exa (`exa_search_results_json`), with the
/// arguments of [`ExaSearchInput`].
#[derive(Clone)]
pub struct ExaSearchResults {
    definition: ToolDefinition,
    client: ExaClient,
    max_output_chars: Option<usize>,
}

exa_tool!(ExaSearchResults);

impl ExaSearchResults {
    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            definition: ToolDefinition::of::<ExaSearchInput>(
                "exa_search_results_json",
                SEARCH_DESCRIPTION,
            )?,
            client: ExaClient::new(api_key, config)?,
            max_output_chars: None,
        })
    }
}

#[async_trait]
impl Tool for ExaSearchResults {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: ExaSearchInput = parse_args(args)?;
        let request = body(
            ("query", json!(input.query)),
            vec![
                ("num_results", Some(json!(input.num_results))),
                ("text", content(input.text_contents_options.as_ref())),
                ("highlights", content(input.highlights.as_ref())),
                ("include_domains", strings(input.include_domains.as_ref())),
                ("exclude_domains", strings(input.exclude_domains.as_ref())),
                ("start_crawl_date", text(input.start_crawl_date.as_ref())),
                ("end_crawl_date", text(input.end_crawl_date.as_ref())),
                ("start_published_date", text(input.start_published_date.as_ref())),
                ("end_published_date", text(input.end_published_date.as_ref())),
                ("use_autoprompt", input.use_autoprompt.map(Value::Bool)),
                ("livecrawl", input.livecrawl.map(|l| json!(l.as_str()))),
                ("summary", content(input.summary.as_ref())),
                ("type", input.search_type.map(|t| json!(t))),
            ],
            &["text", "summary", "extras"],
        );
        let reply = self.client.search(&request).await.map_err(visible)?;
        Ok(self.output(&reply))
    }
}

/// Finds pages similar to a URL with Exa (`exa_find_similar_results_json`),
/// with the arguments of [`ExaFindSimilarInput`].
#[derive(Clone)]
pub struct ExaFindSimilarResults {
    definition: ToolDefinition,
    client: ExaClient,
    max_output_chars: Option<usize>,
}

exa_tool!(ExaFindSimilarResults);

impl ExaFindSimilarResults {
    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            definition: ToolDefinition::of::<ExaFindSimilarInput>(
                "exa_find_similar_results_json",
                FIND_SIMILAR_DESCRIPTION,
            )?,
            client: ExaClient::new(api_key, config)?,
            max_output_chars: None,
        })
    }
}

#[async_trait]
impl Tool for ExaFindSimilarResults {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: ExaFindSimilarInput = parse_args(args)?;
        let request = body(
            ("url", json!(input.url)),
            vec![
                ("num_results", Some(json!(input.num_results))),
                ("text", content(input.text_contents_options.as_ref())),
                ("highlights", content(input.highlights.as_ref())),
                ("include_domains", strings(input.include_domains.as_ref())),
                ("exclude_domains", strings(input.exclude_domains.as_ref())),
                ("start_crawl_date", text(input.start_crawl_date.as_ref())),
                ("end_crawl_date", text(input.end_crawl_date.as_ref())),
                ("start_published_date", text(input.start_published_date.as_ref())),
                ("end_published_date", text(input.end_published_date.as_ref())),
                ("exclude_source_domain", input.exclude_source_domain.map(Value::Bool)),
                ("category", text(input.category.as_ref())),
                ("livecrawl", input.livecrawl.map(|l| json!(l.as_str()))),
                ("summary", content(input.summary.as_ref())),
            ],
            &["text", "summary"],
        );
        let reply = self.client.find_similar(&request).await.map_err(visible)?;
        Ok(self.output(&reply))
    }
}

fn parse_args<A: serde::de::DeserializeOwned>(args: Value) -> Result<A> {
    serde_json::from_value(args)
        .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))
}

/// Turns failures the model may learn from into [`Error::Tool`], as the
/// Python tools return the error text; the key was already removed.
fn visible(error: Error) -> Error {
    match error {
        Error::Provider { provider, status: Some(status), message, .. } => {
            Error::Tool(format!("{provider} returned status {status}: {message}"))
        }
        Error::Provider { provider, status: None, message, .. } => {
            Error::Tool(format!("{provider} returned an error: {message}"))
        }
        Error::Transport { message, .. } => Error::Tool(format!("the request failed: {message}")),
        Error::Timeout(after) => Error::Tool(format!("the request timed out after {after:?}")),
        Error::LimitExceeded(message) => Error::Tool(format!("limit exceeded: {message}")),
        Error::Parse(message) => Error::Tool(message),
        other => other,
    }
}
