//! Wolfram|Alpha answers, like `WolframAlphaTool` of LangChain JS, over the
//! Wolfram|Alpha LLM API (`/api/v1/llm-api`), which returns text written for
//! language models.
//!
//! The app id (`WOLFRAM_APP_ID` for [`WolframAlphaTool::from_env`]) travels
//! as the `appid` query parameter, as the API requires. It is held as a
//! [`SecretString`], left out of `Debug` output, removed from errors (request
//! URLs never appear in them) and from the returned text.

use std::fmt;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, default_config, definition, limit_chars, parse_args, query_string,
    required, shorten, tool_setters, visible,
};

const PROVIDER: &str = "wolframalpha";
const ENDPOINT: &str = "https://www.wolframalpha.com";
/// Environment variable read by [`WolframAlphaTool::from_env`].
pub const WOLFRAM_APP_ID_VARIABLE: &str = "WOLFRAM_APP_ID";
const MAX_QUERY_CHARS: usize = 1000;

const DESCRIPTION: &str = "A wrapper around Wolfram Alpha. Useful for when you need to answer \
     questions about Math, Science, Technology, Culture, Society and Everyday Life. Input should \
     be a search query.";

/// Arguments of [`WolframAlphaTool`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WolframAlphaInput {
    /// The question, in plain words or as a formula.
    pub input: String,
}

/// Asks Wolfram|Alpha and returns its text answer.
#[derive(Clone)]
pub struct WolframAlphaTool {
    definition: ToolDefinition,
    http: HttpClient,
    app_id: SecretString,
    max_output_chars: usize,
}

impl fmt::Debug for WolframAlphaTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WolframAlphaTool")
            .field("name", &self.definition.name)
            .field("app_id", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

tool_setters!(WolframAlphaTool);

impl WolframAlphaTool {
    /// The tool `wolfram_alpha` with this app id.
    pub fn new(app_id: &SecretString) -> Result<Self> {
        Self::with_config(app_id, default_config(ENDPOINT))
    }

    /// Reads the app id from `WOLFRAM_APP_ID`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(WOLFRAM_APP_ID_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(app_id: &SecretString, config: HttpConfig) -> Result<Self> {
        let app_id = SecretString::new(app_id.expose().trim());
        if app_id.expose().is_empty() {
            return Err(Error::Config("the Wolfram|Alpha app id is empty".into()));
        }
        let http = HttpClient::new(PROVIDER, config)?.with_redacted(&app_id);
        Ok(Self {
            definition: definition::<WolframAlphaInput>("wolfram_alpha", DESCRIPTION),
            http,
            app_id,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }
}

#[async_trait]
impl Tool for WolframAlphaTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let WolframAlphaInput { input } = parse_args(args)?;
        let query = shorten(required("query", &input)?, MAX_QUERY_CHARS);
        let max_chars = self.max_output_chars.to_string();
        let path = format!(
            "/api/v1/llm-api?{}",
            query_string(&[
                ("input", &query),
                ("maxchars", &max_chars),
                ("appid", self.app_id.expose()),
            ])
        );
        let body = self.http.get_bytes(&path).await.map_err(visible)?;
        let text = String::from_utf8_lossy(&body).replace(self.app_id.expose(), "[REDACTED]");
        Ok(limit_chars(text, self.max_output_chars))
    }
}
