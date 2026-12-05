//! Stack Exchange search, like `StackExchangeTool` of LangChain Python, over
//! the Stack Exchange API 2.3 (`/search/advanced`).
//!
//! The site is Stack Overflow unless set. A key (from stackapps.org) is
//! optional and only raises the daily quota; it travels as the `key` query
//! parameter and is removed from errors. The API compresses its replies with
//! gzip whether or not the client asks for it, so gzip bodies are inflated
//! here (bounded by the client's reply size limit); error replies may still
//! arrive compressed, so their text can be unreadable, but the status is
//! reported.

use std::fmt;
use std::fmt::Write as _;
use std::io::Read as _;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, default_config, definition, limit_chars, parse_args, query_string,
    required, shorten, strip_html, tool_setters, visible,
};

const PROVIDER: &str = "stackexchange";
const ENDPOINT: &str = "https://api.stackexchange.com";
const MAX_QUERY_CHARS: usize = 300;
const MAX_EXCERPT_CHARS: usize = 500;

const DESCRIPTION: &str = "A wrapper around StackExchange. Useful for when you need to answer \
     specific programming questions code excerpts, code examples and solutions Input should be \
     a fully formed question.";

/// Arguments of [`StackExchangeTool`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StackExchangeInput {
    /// The question to search for.
    pub query: String,
}

/// Searches a Stack Exchange site and returns, for each of the top 3
/// questions, its title, an excerpt of its body, its score, whether it is
/// answered, and its link.
#[derive(Clone)]
pub struct StackExchangeTool {
    definition: ToolDefinition,
    http: HttpClient,
    site: String,
    key: Option<SecretString>,
    max_results: usize,
    max_output_chars: usize,
}

impl fmt::Debug for StackExchangeTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StackExchangeTool")
            .field("name", &self.definition.name)
            .field("site", &self.site)
            .field("key", &self.key.as_ref().map(|_| "[REDACTED]"))
            .field("max_results", &self.max_results)
            .finish_non_exhaustive()
    }
}

tool_setters!(StackExchangeTool);

impl StackExchangeTool {
    /// The tool `stack_exchange`, searching Stack Overflow without a key.
    pub fn new() -> Result<Self> {
        Self::with_config(default_config(ENDPOINT))
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(config: HttpConfig) -> Result<Self> {
        Ok(Self {
            definition: definition::<StackExchangeInput>("stack_exchange", DESCRIPTION),
            http: HttpClient::new(PROVIDER, config)?,
            site: "stackoverflow".into(),
            key: None,
            max_results: 3,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }

    /// Searches another site, such as `superuser` or `math`.
    #[must_use]
    pub fn with_site(mut self, site: impl Into<String>) -> Self {
        self.site = site.into();
        self
    }

    /// Sends an app key, for a larger quota.
    #[must_use]
    pub fn with_key(mut self, key: &SecretString) -> Self {
        self.http = self.http.with_redacted(key);
        self.key = Some(key.clone());
        self
    }

    /// Returns at most `k` questions (1 to 100, 3 by default).
    #[must_use]
    pub fn with_max_results(mut self, k: usize) -> Self {
        self.max_results = k.clamp(1, 100);
        self
    }
}

#[async_trait]
impl Tool for StackExchangeTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let StackExchangeInput { query } = parse_args(args)?;
        let query = shorten(required("query", &query)?, MAX_QUERY_CHARS);
        let page_size = self.max_results.to_string();
        let mut pairs = vec![
            ("q", query.as_str()),
            ("site", self.site.as_str()),
            ("order", "desc"),
            ("sort", "relevance"),
            ("pagesize", &page_size),
            ("filter", "withbody"),
        ];
        if let Some(key) = &self.key {
            pairs.push(("key", key.expose()));
        }
        let path = format!("/2.3/search/advanced?{}", query_string(&pairs));
        let body = self.http.get_bytes(&path).await.map_err(visible)?;
        let body = gunzip(&body, self.http.max_response_bytes()).map_err(visible)?;
        let reply: Value = serde_json::from_slice(&body)
            .map_err(|e| Error::Tool(format!("unexpected Stack Exchange reply: {e}")))?;
        if let Some(message) = reply.get("error_message").and_then(Value::as_str) {
            return Err(Error::Tool(format!("Stack Exchange returned an error: {message}")));
        }
        let mut text = String::new();
        let items = reply.get("items").and_then(Value::as_array).cloned().unwrap_or_default();
        for item in items.iter().take(self.max_results) {
            let field = |name: &str| item.get(name).and_then(Value::as_str).unwrap_or_default();
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            let _ = write!(
                text,
                "Question: {}\n{}\nScore: {}, answered: {}, link: {}",
                strip_html(field("title")),
                shorten(&strip_html(field("body")), MAX_EXCERPT_CHARS),
                item.get("score").and_then(Value::as_i64).unwrap_or_default(),
                item.get("is_answered").and_then(Value::as_bool).unwrap_or_default(),
                field("link"),
            );
        }
        if text.is_empty() {
            return Ok(format!("No relevant results found for '{query}' on {}", self.site));
        }
        if let Some(key) = &self.key {
            text = text.replace(key.expose(), "[REDACTED]");
        }
        Ok(limit_chars(text, self.max_output_chars))
    }
}

/// Inflates a gzip body (one that starts with the gzip magic bytes) to at
/// most `max` bytes; other bodies are returned as they are.
pub(crate) fn gunzip(body: &[u8], max: usize) -> Result<Vec<u8>> {
    if !body.starts_with(&[0x1f, 0x8b]) {
        return Ok(body.to_vec());
    }
    let mut inflated = Vec::new();
    let limit = u64::try_from(max).unwrap_or(u64::MAX).saturating_add(1);
    flate2::read::GzDecoder::new(body)
        .take(limit)
        .read_to_end(&mut inflated)
        .map_err(|e| Error::Parse(format!("the Stack Exchange reply is not valid gzip: {e}")))?;
    if inflated.len() > max {
        return Err(Error::LimitExceeded(format!("the inflated reply is larger than {max} bytes")));
    }
    Ok(inflated)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::io::Write as _;

    use super::*;

    #[test]
    fn inflates_gzip_within_the_limit() {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        encoder.write_all(&[b'a'; 10_000]).unwrap();
        let compressed = encoder.finish().unwrap();
        assert_eq!(gunzip(&compressed, 10_000).unwrap().len(), 10_000);
        assert!(matches!(gunzip(&compressed, 9_999), Err(Error::LimitExceeded(_))));
        assert_eq!(gunzip(b"{}", 10).unwrap(), b"{}");
        assert!(gunzip(&[0x1f, 0x8b, 0, 0], 10).is_err());
    }
}
