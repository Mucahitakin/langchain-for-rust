//! Retrieving documents with Exa search, like Python's `ExaSearchRetriever`.

use async_trait::async_trait;
use langchain_core::{Document, Error, Result, Retriever, SecretString};
use langchain_http::HttpConfig;
use serde_json::{Map, Value, json};

use crate::BASE_URL;
use crate::client::{ExaClient, body};
use crate::tools::{Livecrawl, bool_or_object};

/// Searches Exa and returns one document per result.
///
/// Defaults are Python's: 10 results, search type `auto`, and the page text
/// as content (`text_contents_options = True`).
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_core::Retriever;
/// use langchain_exa::ExaSearchRetriever;
/// use serde_json::json;
///
/// let retriever = ExaSearchRetriever::from_env()?
///     .with_k(3)
///     .with_highlights(json!(true))?;
/// let documents = retriever.retrieve("the latest Rust release").await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct ExaSearchRetriever {
    client: ExaClient,
    k: u32,
    include_domains: Option<Vec<String>>,
    exclude_domains: Option<Vec<String>>,
    start_crawl_date: Option<String>,
    end_crawl_date: Option<String>,
    start_published_date: Option<String>,
    end_published_date: Option<String>,
    use_autoprompt: Option<bool>,
    search_type: String,
    highlights: Option<Value>,
    text_contents_options: Value,
    livecrawl: Option<Livecrawl>,
    summary: Option<Value>,
}

impl ExaSearchRetriever {
    /// A retriever with this key.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(api_key, HttpConfig::new(BASE_URL))
    }

    /// Reads the key from `EXA_API_KEY` (and the endpoint from
    /// `EXA_BASE_URL`, when set).
    pub fn from_env() -> Result<Self> {
        let (key, config) = ExaClient::env()?;
        Self::with_config(&key, config)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            client: ExaClient::new(api_key, config)?,
            k: 10,
            include_domains: None,
            exclude_domains: None,
            start_crawl_date: None,
            end_crawl_date: None,
            start_published_date: None,
            end_published_date: None,
            use_autoprompt: None,
            search_type: "auto".into(),
            highlights: None,
            text_contents_options: Value::Bool(true),
            livecrawl: None,
            summary: None,
        })
    }

    /// The number of results (1 to 100; 10 by default).
    #[must_use]
    pub fn with_k(mut self, k: u32) -> Self {
        self.k = k;
        self
    }

    /// Searches only these domains.
    #[must_use]
    pub fn with_include_domains(mut self, domains: Vec<String>) -> Self {
        self.include_domains = Some(domains);
        self
    }

    /// Leaves out these domains.
    #[must_use]
    pub fn with_exclude_domains(mut self, domains: Vec<String>) -> Self {
        self.exclude_domains = Some(domains);
        self
    }

    /// Results crawled after this date (`YYYY-MM-DD` or ISO 8601).
    #[must_use]
    pub fn with_start_crawl_date(mut self, date: impl Into<String>) -> Self {
        self.start_crawl_date = Some(date.into());
        self
    }

    /// Results crawled before this date.
    #[must_use]
    pub fn with_end_crawl_date(mut self, date: impl Into<String>) -> Self {
        self.end_crawl_date = Some(date.into());
        self
    }

    /// Results published after this date.
    #[must_use]
    pub fn with_start_published_date(mut self, date: impl Into<String>) -> Self {
        self.start_published_date = Some(date.into());
        self
    }

    /// Results published before this date.
    #[must_use]
    pub fn with_end_published_date(mut self, date: impl Into<String>) -> Self {
        self.end_published_date = Some(date.into());
        self
    }

    /// Whether Exa rewrites the query (deprecated by Exa).
    #[must_use]
    pub fn with_use_autoprompt(mut self, use_autoprompt: bool) -> Self {
        self.use_autoprompt = Some(use_autoprompt);
        self
    }

    /// The search type, such as `auto` (the default), `deep` or `fast`.
    #[must_use]
    pub fn with_type(mut self, search_type: impl Into<String>) -> Self {
        self.search_type = search_type.into();
        self
    }

    /// Highlights of each result: `true`, or an object of options such as
    /// `{"num_sentences": 3}`.
    pub fn with_highlights(mut self, highlights: Value) -> Result<Self> {
        self.highlights = Some(bool_or_object("highlights", highlights)?);
        Ok(self)
    }

    /// How the page text is fetched: `true` (the default), or an object of
    /// options such as `{"max_characters": 2000}`.
    pub fn with_text_contents_options(mut self, options: Value) -> Result<Self> {
        let options = bool_or_object("text_contents_options", options)?;
        if options == Value::Bool(false) {
            return Err(Error::InvalidInput(
                "text_contents_options must be true or an object of options".into(),
            ));
        }
        self.text_contents_options = options;
        Ok(self)
    }

    /// Whether pages missing from the index are crawled live.
    #[must_use]
    pub fn with_livecrawl(mut self, livecrawl: Livecrawl) -> Self {
        self.livecrawl = Some(livecrawl);
        self
    }

    /// A summary of each result: `true`, or `{"query": "..."}`.
    pub fn with_summary(mut self, summary: Value) -> Result<Self> {
        self.summary = Some(bool_or_object("summary", summary)?);
        Ok(self)
    }

    fn request(&self, query: &str) -> Value {
        let list = |v: &Option<Vec<String>>| v.as_ref().map(|d| json!(d));
        let text = |v: &Option<String>| v.as_ref().map(|d| json!(d));
        body(
            ("query", json!(query)),
            vec![
                ("num_results", Some(json!(self.k))),
                ("text", Some(self.text_contents_options.clone())),
                ("highlights", self.highlights.clone()),
                ("include_domains", list(&self.include_domains)),
                ("exclude_domains", list(&self.exclude_domains)),
                ("start_crawl_date", text(&self.start_crawl_date)),
                ("end_crawl_date", text(&self.end_crawl_date)),
                ("start_published_date", text(&self.start_published_date)),
                ("end_published_date", text(&self.end_published_date)),
                ("use_autoprompt", self.use_autoprompt.map(Value::Bool)),
                ("livecrawl", self.livecrawl.map(|l| json!(l.as_str()))),
                ("summary", self.summary.clone()),
                ("type", Some(json!(self.search_type))),
            ],
            &["text", "summary", "extras"],
        )
    }
}

#[async_trait]
impl Retriever for ExaSearchRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let reply = self.client.search(&self.request(query)).await?;
        let results = reply
            .get("results")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Parse("the Exa reply has no results".into()))?;
        Ok(results.iter().map(document).collect())
    }
}

/// A result as a document, with Python's metadata.
fn document(result: &Value) -> Document {
    let mut metadata = Map::new();
    for (key, field) in [
        ("title", "title"),
        ("url", "url"),
        ("id", "id"),
        ("score", "score"),
        ("published_date", "publishedDate"),
        ("author", "author"),
    ] {
        metadata.insert(key.into(), result.get(field).cloned().unwrap_or(Value::Null));
    }
    for (key, field) in [
        ("highlights", "highlights"),
        ("highlight_scores", "highlightScores"),
        ("summary", "summary"),
    ] {
        let value = result.get(field).filter(|v| match v {
            Value::Null | Value::Bool(false) => false,
            Value::String(s) => !s.is_empty(),
            Value::Array(a) => !a.is_empty(),
            Value::Object(o) => !o.is_empty(),
            _ => true,
        });
        if let Some(value) = value {
            metadata.insert(key.into(), value.clone());
        }
    }
    let text = result.get("text").and_then(Value::as_str).unwrap_or_default();
    let mut document = Document::new(text);
    document.metadata = metadata;
    document
}
