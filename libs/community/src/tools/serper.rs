//! Google results through Serper (`google.serper.dev`), like `Serper` of
//! LangChain JS.
//!
//! The key (`SERPER_API_KEY` for [`Serper::from_env`]) is sent in the
//! `X-API-KEY` header and removed from errors. Like LangChain, the reply is
//! boiled down to the most direct answer: the answer box, sports results,
//! the knowledge graph's description, else the snippets of the organic
//! results.

use std::fmt;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, default_config, definition, limit_chars, parse_args, required,
    shorten, tool_setters, visible,
};

const PROVIDER: &str = "serper";
const ENDPOINT: &str = "https://google.serper.dev";
/// Environment variable read by [`Serper::from_env`].
pub const SERPER_API_KEY_VARIABLE: &str = "SERPER_API_KEY";
const MAX_QUERY_CHARS: usize = 500;
const NO_RESULT: &str = "No good search result found";

const DESCRIPTION: &str = "a search engine. useful for when you need to answer questions about \
     current events. input should be a search query.";

/// Arguments of [`Serper`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SerperInput {
    /// The search query.
    pub input: String,
}

/// Searches Google through Serper and returns the most direct answer.
#[derive(Clone)]
pub struct Serper {
    definition: ToolDefinition,
    http: HttpClient,
    gl: String,
    hl: String,
    num: usize,
    max_output_chars: usize,
}

impl fmt::Debug for Serper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Serper")
            .field("name", &self.definition.name)
            .field("gl", &self.gl)
            .field("hl", &self.hl)
            .field("num", &self.num)
            .finish_non_exhaustive()
    }
}

tool_setters!(Serper);

impl Serper {
    /// The tool `search` with this key, for `gl=us` and `hl=en`.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `SERPER_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(SERPER_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        let http = HttpClient::new(PROVIDER, config)?.with_secret("x-api-key", "", api_key)?;
        Ok(Self {
            definition: definition::<SerperInput>("search", DESCRIPTION),
            http,
            gl: "us".into(),
            hl: "en".into(),
            num: 10,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }

    /// Sets the country (`gl`) and language (`hl`) of the search.
    #[must_use]
    pub fn with_locale(mut self, gl: impl Into<String>, hl: impl Into<String>) -> Self {
        self.gl = gl.into();
        self.hl = hl.into();
        self
    }

    /// Asks for `num` organic results (1 to 100, 10 by default).
    #[must_use]
    pub fn with_num(mut self, num: usize) -> Self {
        self.num = num.clamp(1, 100);
        self
    }
}

#[async_trait]
impl Tool for Serper {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let SerperInput { input } = parse_args(args)?;
        let query = shorten(required("query", &input)?, MAX_QUERY_CHARS);
        let body = json!({"q": query, "gl": self.gl, "hl": self.hl, "num": self.num});
        let reply: Value = self.http.post_json("/search", &body).await.map_err(visible)?;
        Ok(limit_chars(summarize(&reply), self.max_output_chars))
    }
}

/// The most direct answer in a Serper reply.
pub(crate) fn summarize(reply: &Value) -> String {
    let text = |pointer: &str| reply.pointer(pointer).and_then(Value::as_str).map(str::to_owned);
    for pointer in [
        "/answerBox/answer",
        "/answerBox/snippet",
        "/answerBox/snippetHighlighted/0",
        "/sportsResults/gameSpotlight",
        "/knowledgeGraph/description",
    ] {
        if let Some(found) = text(pointer) {
            return found;
        }
    }
    let snippets: Vec<&str> = reply
        .get("organic")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .filter_map(|r| r.get("snippet").and_then(Value::as_str))
        .collect();
    if snippets.is_empty() { NO_RESULT.into() } else { snippets.join(" ") }
}
