//! DuckDuckGo web search, like `DuckDuckGoSearch` of LangChain JS, through
//! DuckDuckGo's HTML endpoint (`https://html.duckduckgo.com/html/`), which
//! needs no key.
//!
//! The results page is parsed with `scraper`: each result's title, link
//! (DuckDuckGo's `/l/?uddg=` redirect is unwrapped to the target) and
//! snippet. Ads are skipped. DuckDuckGo limits automated use; when it
//! answers with its "anomaly" page instead of results, the tool reports
//! that it was rate limited.

use std::fmt;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use scraper::{ElementRef, Html, Selector};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, default_config, definition, limit_chars, parse_args, query_string,
    required, shorten, to_json, tool_setters, visible,
};

const PROVIDER: &str = "duckduckgo";
const ENDPOINT: &str = "https://html.duckduckgo.com";
const MAX_QUERY_CHARS: usize = 500;
const MAX_SNIPPET_CHARS: usize = 1000;

const DESCRIPTION: &str = "A search engine. Useful for when you need to answer questions about \
     current events. Input should be a search query.";

/// Arguments of [`DuckDuckGoSearch`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DuckDuckGoInput {
    /// The search query.
    pub input: String,
}

/// One search result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DuckDuckGoResult {
    /// The page title.
    pub title: String,
    /// The page URL.
    pub link: String,
    /// The snippet DuckDuckGo shows.
    pub snippet: String,
}

/// Searches DuckDuckGo and returns a JSON array of `{title, link,
/// snippet}`, at most 10 by default.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::tools::DuckDuckGoSearch;
/// use langchain_core::Tool;
/// use serde_json::json;
///
/// let tool = DuckDuckGoSearch::new()?.with_max_results(5);
/// let text = tool.call(json!({"input": "rust async book"})).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct DuckDuckGoSearch {
    definition: ToolDefinition,
    http: HttpClient,
    max_results: usize,
    region: Option<String>,
    max_output_chars: usize,
}

impl fmt::Debug for DuckDuckGoSearch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DuckDuckGoSearch")
            .field("name", &self.definition.name)
            .field("max_results", &self.max_results)
            .field("region", &self.region)
            .finish_non_exhaustive()
    }
}

tool_setters!(DuckDuckGoSearch);

impl DuckDuckGoSearch {
    /// The tool `duckduckgo-search`.
    pub fn new() -> Result<Self> {
        Self::with_config(default_config(ENDPOINT))
    }

    /// Uses another endpoint or limits, for example a test server;
    /// `config.base_url` is the origin, without `/html/`.
    pub fn with_config(config: HttpConfig) -> Result<Self> {
        Ok(Self {
            definition: definition::<DuckDuckGoInput>("duckduckgo-search", DESCRIPTION),
            http: HttpClient::new(PROVIDER, config)?,
            max_results: 10,
            region: None,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }

    /// Returns at most `k` results (at least 1).
    #[must_use]
    pub fn with_max_results(mut self, k: usize) -> Self {
        self.max_results = k.max(1);
        self
    }

    /// Searches in a region, such as `us-en` or `de-de` (DuckDuckGo's `kl`).
    #[must_use]
    pub fn with_region(mut self, region: impl Into<String>) -> Self {
        self.region = Some(region.into());
        self
    }

    /// Searches and returns the parsed results.
    pub async fn search(&self, query: &str) -> Result<Vec<DuckDuckGoResult>> {
        let query = required("query", query)?;
        let query = shorten(query, MAX_QUERY_CHARS);
        let mut fields = vec![("q", query.as_str())];
        if let Some(region) = &self.region {
            fields.push(("kl", region.as_str()));
        }
        let body = query_string(&fields);
        let reply = self
            .http
            .send_raw("POST", "/html/", Some(("application/x-www-form-urlencoded", body.into())))
            .await
            .map_err(visible)?;
        let html = String::from_utf8_lossy(&reply.body);
        // DuckDuckGo answers automated traffic with 202 and a challenge page.
        if reply.status == 202 || html.contains("anomaly-modal") {
            return Err(Error::Tool(
                "DuckDuckGo refused the request (rate limited); try again later".into(),
            ));
        }
        parse_results(&html, self.max_results)
    }
}

#[async_trait]
impl Tool for DuckDuckGoSearch {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let DuckDuckGoInput { input } = parse_args(args)?;
        let results = self.search(&input).await?;
        if results.is_empty() {
            return Ok("No good DuckDuckGo Search Result was found".into());
        }
        Ok(limit_chars(to_json(&results)?, self.max_output_chars))
    }
}

fn selector(css: &str) -> Result<Selector> {
    Selector::parse(css).map_err(|_| Error::Config(format!("bad selector `{css}`")))
}

/// Reads the results of DuckDuckGo's HTML page, iterating over the parsed
/// document without recursion.
pub(crate) fn parse_results(html: &str, max: usize) -> Result<Vec<DuckDuckGoResult>> {
    let document = Html::parse_document(html);
    let result = selector("div.result")?;
    let title = selector("a.result__a")?;
    let snippet = selector(".result__snippet")?;
    let mut results = Vec::new();
    for node in document.select(&result) {
        if results.len() >= max {
            break;
        }
        let classes = node.value().attr("class").unwrap_or_default();
        if classes.split_whitespace().any(|c| c == "result--ad") {
            continue;
        }
        let Some(anchor) = node.select(&title).next() else { continue };
        let Some(link) = anchor.value().attr("href").and_then(unwrap_link) else { continue };
        let snippet = node.select(&snippet).next().map(text_of).unwrap_or_default();
        results.push(DuckDuckGoResult {
            title: text_of(anchor),
            link,
            snippet: shorten(&snippet, MAX_SNIPPET_CHARS),
        });
    }
    Ok(results)
}

fn text_of(element: ElementRef<'_>) -> String {
    element.text().collect::<String>().split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The target of a result link: DuckDuckGo's redirect
/// (`//duckduckgo.com/l/?uddg=<encoded URL>&rut=…`) is unwrapped; only
/// http(s) URLs are kept.
fn unwrap_link(href: &str) -> Option<String> {
    let target = match href.split_once("uddg=") {
        Some((_, rest)) => percent_decode(rest.split('&').next().unwrap_or_default())?,
        None => href.to_owned(),
    };
    let lower = target.to_ascii_lowercase();
    (lower.starts_with("https://") || lower.starts_with("http://")).then_some(target)
}

/// Decodes `%XX` escapes; `None` when the result is not UTF-8.
fn percent_decode(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| char::from(b).to_digit(16);
        if bytes[i] == b'%'
            && let (Some(high), Some(low)) =
                (bytes.get(i + 1).and_then(|&b| hex(b)), bytes.get(i + 2).and_then(|&b| hex(b)))
        {
            decoded.push(u8::try_from(high * 16 + low).ok()?);
            i += 3;
            continue;
        }
        decoded.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(decoded).ok()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn unwraps_redirects() {
        assert_eq!(
            unwrap_link("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&rut=x"),
            Some("https://example.com/a?b=1".into())
        );
        assert_eq!(unwrap_link("https://direct.example"), Some("https://direct.example".into()));
        assert_eq!(unwrap_link("//duckduckgo.com/l/?uddg=javascript%3Aalert(1)"), None);
        assert_eq!(unwrap_link("/relative"), None);
        assert_eq!(percent_decode("%E2%9C%93%zz"), Some("✓%zz".into()));
    }
}
