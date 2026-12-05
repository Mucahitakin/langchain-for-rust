//! Google results through SerpApi, like `SerpAPI` of LangChain JS.
//!
//! The key (`SERPAPI_API_KEY` for [`SerpApi::from_env`]) travels as the
//! `api_key` query parameter, as SerpApi requires; it is removed from
//! errors and never appears in `Debug` output (request URLs are never put
//! in errors).
//!
//! Like LangChain, the reply is boiled down to the most direct answer: the
//! answer box, then sports results, top stories or news, else snippets of
//! the knowledge graph and the first organic result.

use std::fmt;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, default_config, definition, limit_chars, parse_args, query_string,
    required, shorten, to_json, tool_setters, visible,
};

const PROVIDER: &str = "serpapi";
const ENDPOINT: &str = "https://serpapi.com";
/// Environment variable read by [`SerpApi::from_env`].
pub const SERPAPI_API_KEY_VARIABLE: &str = "SERPAPI_API_KEY";
const MAX_QUERY_CHARS: usize = 500;
const NO_RESULT: &str = "No good search result found";

const DESCRIPTION: &str = "a search engine. useful for when you need to answer questions about \
     current events. input should be a search query.";

/// Arguments of [`SerpApi`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SerpApiInput {
    /// The search query.
    pub input: String,
}

/// Searches Google through SerpApi and returns the most direct answer it
/// finds, as text or JSON.
#[derive(Clone)]
pub struct SerpApi {
    definition: ToolDefinition,
    http: HttpClient,
    api_key: SecretString,
    params: Vec<(String, String)>,
    max_output_chars: usize,
}

impl fmt::Debug for SerpApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SerpApi")
            .field("name", &self.definition.name)
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

tool_setters!(SerpApi);

impl SerpApi {
    /// The tool `search` with this key, searching Google.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `SERPAPI_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(SERPAPI_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        let api_key = SecretString::new(api_key.expose().trim());
        if api_key.expose().is_empty() {
            return Err(Error::Config("the SerpApi key is empty".into()));
        }
        let http = HttpClient::new(PROVIDER, config)?.with_redacted(&api_key);
        Ok(Self {
            definition: definition::<SerpApiInput>("search", DESCRIPTION),
            http,
            api_key,
            params: vec![("engine".into(), "google".into())],
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }

    /// Sets a search parameter of SerpApi, such as `engine` (`google` by
    /// default), `gl`, `hl`, `location` or `num`. `api_key` and `q` cannot be
    /// set this way.
    pub fn with_param(mut self, name: &str, value: &str) -> Result<Self> {
        if matches!(name, "api_key" | "q" | "output") || name.is_empty() {
            return Err(Error::InvalidInput(format!("`{name}` cannot be set as a parameter")));
        }
        self.params.retain(|(n, _)| n != name);
        self.params.push((name.to_owned(), value.to_owned()));
        Ok(self)
    }
}

#[async_trait]
impl Tool for SerpApi {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let SerpApiInput { input } = parse_args(args)?;
        let query = shorten(required("query", &input)?, MAX_QUERY_CHARS);
        let mut pairs: Vec<(&str, &str)> =
            self.params.iter().map(|(n, v)| (n.as_str(), v.as_str())).collect();
        pairs.push(("q", &query));
        pairs.push(("api_key", self.api_key.expose()));
        let path = format!("/search?{}", query_string(&pairs));
        let reply: Value = self.http.get_json(&path).await.map_err(visible)?;
        let text = summarize(&reply)?;
        // A reply that quotes the request could contain the key.
        let text = text.replace(self.api_key.expose(), "[REDACTED]");
        Ok(limit_chars(text, self.max_output_chars))
    }
}

/// The most direct answer in a SerpApi reply, as LangChain JS picks it.
pub(crate) fn summarize(reply: &Value) -> Result<String> {
    if let Some(error) = reply.get("error").and_then(Value::as_str) {
        return Err(Error::Tool(format!("SerpApi returned an error: {error}")));
    }
    let answer_box = reply
        .get("answer_box_list")
        .and_then(|list| list.get(0))
        .or_else(|| reply.get("answer_box"))
        .filter(|b| b.is_object());
    if let Some(answer_box) = answer_box {
        for key in ["result", "answer", "snippet"] {
            if let Some(text) = answer_box.get(key).and_then(Value::as_str) {
                return Ok(text.to_owned());
            }
        }
        if let Some(words) = answer_box.get("snippet_highlighted_words").and_then(Value::as_array) {
            let words: Vec<&str> = words.iter().filter_map(Value::as_str).collect();
            return Ok(words.join(","));
        }
        let scalars: Map<String, Value> = answer_box
            .as_object()
            .into_iter()
            .flatten()
            .filter(|(_, v)| match v {
                Value::String(s) => !s.starts_with("http"),
                Value::Array(_) | Value::Object(_) => false,
                _ => true,
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        return to_json(&scalars);
    }
    for key in ["events_results", "sports_results", "top_stories", "news_results"] {
        if let Some(value) = reply.get(key).filter(|v| !v.is_null()) {
            return to_json(value);
        }
    }
    let mut snippets: Vec<Value> = Vec::new();
    if let Some(graph) = reply.get("knowledge_graph").and_then(Value::as_object) {
        if let Some(description) = graph.get("description").and_then(Value::as_str) {
            snippets.push(Value::String(description.to_owned()));
        }
        let title = graph.get("title").and_then(Value::as_str).unwrap_or_default();
        for (key, value) in graph {
            let Some(value) = value.as_str() else { continue };
            let skip = key == "title"
                || key == "description"
                || key.ends_with("_stick")
                || key.ends_with("_link")
                || key.starts_with("http")
                || value.starts_with("http");
            if !skip {
                snippets.push(Value::String(format!("{title} {key}: {value}")));
            }
        }
    }
    if let Some(first) = reply.pointer("/organic_results/0") {
        if let Some(snippet) = first.get("snippet").filter(|s| s.is_string()) {
            snippets.push(snippet.clone());
        } else if let Some(words) = first.get("snippet_highlighted_words") {
            snippets.push(words.clone());
        } else if let Some(link) = first.get("link").filter(|s| s.is_string()) {
            snippets.push(link.clone());
        }
    }
    if snippets.is_empty() {
        return Ok(NO_RESULT.into());
    }
    to_json(&snippets)
}
