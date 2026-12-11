//! Wikipedia pages as documents, LangChain's `WikipediaRetriever` and the
//! `WikipediaAPIWrapper` it shares with
//! [`WikipediaQueryRun`](crate::tools::WikipediaQueryRun).
//!
//! The wrapper speaks the MediaWiki Action API (`/w/api.php`) the way the
//! `wikipedia` Python package does: a full-text search for the top titles,
//! then each page by its exact title (`auto_suggest=False`), following
//! redirects. Missing pages and disambiguation pages are skipped, as Python
//! skips `PageError` and `DisambiguationError`.

use std::fmt;

use async_trait::async_trait;
use langchain_core::retrievers::Retriever;
use langchain_core::{Document, Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value, json};

use crate::tools::common::{default_config, query_string, visible};

const PROVIDER: &str = "wikipedia";
/// Longest query sent, in characters, Python's `WIKIPEDIA_MAX_QUERY_LENGTH`.
pub const WIKIPEDIA_MAX_QUERY_LENGTH: usize = 300;
/// The answer of [`WikipediaAPIWrapper::run`] when no page was found.
pub const NO_RESULT: &str = "No good Wikipedia Search Result was found";

/// A page as the `wikipedia` package loads it.
struct Page {
    pageid: i64,
    url: String,
    content: String,
    summary: String,
    revision_id: Option<i64>,
    parent_id: Option<i64>,
}

/// LangChain's `WikipediaAPIWrapper`: `top_k_results` (3),
/// `lang` (`en`), `load_all_available_meta` (false) and
/// `doc_content_chars_max` (4000).
#[derive(Clone)]
pub struct WikipediaAPIWrapper {
    http: HttpClient,
    top_k_results: usize,
    load_all_available_meta: bool,
    doc_content_chars_max: usize,
}

impl fmt::Debug for WikipediaAPIWrapper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WikipediaAPIWrapper")
            .field("top_k_results", &self.top_k_results)
            .field("load_all_available_meta", &self.load_all_available_meta)
            .field("doc_content_chars_max", &self.doc_content_chars_max)
            .finish_non_exhaustive()
    }
}

impl WikipediaAPIWrapper {
    /// The wrapper for English Wikipedia.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] when the HTTP client cannot be built.
    pub fn new() -> Result<Self> {
        Self::with_language("en")
    }

    /// The wrapper for the Wikipedia in `lang`, such as `de` or `pt-br`
    /// (2 to 20 lowercase letters and `-`), Python's `lang`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] for a code that is not a language code.
    pub fn with_language(lang: &str) -> Result<Self> {
        let valid = (2..=20).contains(&lang.len())
            && lang.bytes().all(|b| b.is_ascii_lowercase() || b == b'-');
        if !valid {
            return Err(Error::Config(format!("`{lang}` is not a Wikipedia language code")));
        }
        Self::with_config(default_config(format!("https://{lang}.wikipedia.org/w/api.php")))
    }

    /// Uses another MediaWiki site or limits; `config.base_url` is the full
    /// URL of its `api.php`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] when the HTTP client cannot be built.
    pub fn with_config(config: HttpConfig) -> Result<Self> {
        Ok(Self {
            http: HttpClient::new(PROVIDER, config)?,
            top_k_results: 3,
            load_all_available_meta: false,
            doc_content_chars_max: 4000,
        })
    }

    /// Reads the top `k` pages, `top_k_results`.
    #[must_use]
    pub fn with_top_k_results(mut self, k: usize) -> Self {
        self.top_k_results = k;
        self
    }

    /// Adds `categories`, `page_url`, `image_urls`, `related_titles`,
    /// `parent_id`, `references`, `revision_id` and `sections` to the
    /// metadata, `load_all_available_meta`.
    #[must_use]
    pub fn with_load_all_available_meta(mut self, load: bool) -> Self {
        self.load_all_available_meta = load;
        self
    }

    /// Cuts texts to `max` characters, `doc_content_chars_max`.
    #[must_use]
    pub fn with_doc_content_chars_max(mut self, max: usize) -> Self {
        self.doc_content_chars_max = max;
        self
    }

    /// Searches and returns `Page: {title}\nSummary: {summary}` for each
    /// page, separated by blank lines and cut to `doc_content_chars_max`,
    /// or [`NO_RESULT`]; Python's `run`.
    ///
    /// # Errors
    ///
    /// [`Error::Tool`] when a request fails or Wikipedia answers with an
    /// error.
    pub async fn run(&self, query: &str) -> Result<String> {
        let mut summaries = Vec::new();
        for title in self.search(query).await? {
            if let Some(page) = self.fetch_page(&title).await? {
                summaries.push(format!("Page: {title}\nSummary: {}", page.summary));
            }
        }
        if summaries.is_empty() {
            return Ok(NO_RESULT.into());
        }
        Ok(cut(&summaries.join("\n\n"), self.doc_content_chars_max))
    }

    /// Searches and returns each page as a document, Python's `load`: the
    /// text cut to `doc_content_chars_max`, with `title`, `summary` and
    /// `source` (the page URL) in the metadata.
    ///
    /// # Errors
    ///
    /// [`Error::Tool`] when a request fails or Wikipedia answers with an
    /// error.
    pub async fn load(&self, query: &str) -> Result<Vec<Document>> {
        let mut documents = Vec::new();
        for title in self.search(query).await? {
            if let Some(page) = self.fetch_page(&title).await? {
                documents.push(self.page_to_document(&title, page).await?);
            }
        }
        Ok(documents)
    }

    async fn get(&self, pairs: &[(&str, &str)]) -> Result<Value> {
        let path = format!("?{}", query_string(pairs));
        let reply: Value = self.http.get_json(&path).await.map_err(visible)?;
        match reply.pointer("/error/info").and_then(Value::as_str) {
            Some(info) => Err(Error::Tool(format!("Wikipedia returned an error: {info}"))),
            None => Ok(reply),
        }
    }

    /// The titles of the top results, `wikipedia.search(query[:300],
    /// results=top_k_results)`.
    async fn search(&self, query: &str) -> Result<Vec<String>> {
        let query: String = query.chars().take(WIKIPEDIA_MAX_QUERY_LENGTH).collect();
        let limit = self.top_k_results.to_string();
        let reply = self
            .get(&[
                ("action", "query"),
                ("list", "search"),
                ("srprop", ""),
                ("srlimit", &limit),
                ("srsearch", &query),
                ("format", "json"),
                ("formatversion", "2"),
            ])
            .await?;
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

    /// `wikipedia.page(title=title, auto_suggest=False)`, or `None` for a
    /// missing or disambiguation page.
    async fn fetch_page(&self, title: &str) -> Result<Option<Page>> {
        let reply = self
            .get(&[
                ("action", "query"),
                ("prop", "info|pageprops|extracts|revisions"),
                ("inprop", "url"),
                ("ppprop", "disambiguation"),
                ("explaintext", "1"),
                ("rvprop", "ids"),
                ("redirects", "1"),
                ("titles", title),
                ("format", "json"),
                ("formatversion", "2"),
            ])
            .await?;
        let Some(page) = reply.pointer("/query/pages/0") else { return Ok(None) };
        let flag = |name: &str| page.get(name).is_some_and(|v| v != &Value::Bool(false));
        if flag("missing") || flag("invalid") {
            return Ok(None);
        }
        if page.pointer("/pageprops/disambiguation").is_some() {
            return Ok(None);
        }
        let Some(pageid) = page.get("pageid").and_then(Value::as_i64) else { return Ok(None) };
        let text = |name: &str| page.get(name).and_then(Value::as_str).unwrap_or("").to_owned();
        let revision = page.pointer("/revisions/0");
        let id = |name: &str| revision.and_then(|r| r.get(name)).and_then(Value::as_i64);
        let pageid_text = pageid.to_string();
        let summary = self
            .get(&[
                ("action", "query"),
                ("prop", "extracts"),
                ("explaintext", "1"),
                ("exintro", "1"),
                ("pageids", &pageid_text),
                ("format", "json"),
                ("formatversion", "2"),
            ])
            .await?;
        let summary =
            summary.pointer("/query/pages/0/extract").and_then(Value::as_str).unwrap_or("");
        Ok(Some(Page {
            pageid,
            url: text("fullurl"),
            content: text("extract"),
            summary: summary.to_owned(),
            revision_id: id("revid"),
            parent_id: id("parentid"),
        }))
    }

    async fn page_to_document(&self, title: &str, page: Page) -> Result<Document> {
        let mut metadata = Map::new();
        metadata.insert("title".into(), json!(title));
        metadata.insert("summary".into(), json!(page.summary));
        metadata.insert("source".into(), json!(page.url));
        if self.load_all_available_meta {
            let id = page.pageid.to_string();
            let categories = self
                .list(&id, &[("prop", "categories"), ("cllimit", "max")], "categories", "title")
                .await?
                .into_iter()
                .map(|c| c.strip_prefix("Category:").map(str::to_owned).unwrap_or(c))
                .collect::<Vec<_>>();
            let images = self.image_urls(&id).await?;
            let links = self
                .list(
                    &id,
                    &[("prop", "links"), ("plnamespace", "0"), ("pllimit", "max")],
                    "links",
                    "title",
                )
                .await?;
            let references = self
                .list(&id, &[("prop", "extlinks"), ("ellimit", "max")], "extlinks", "url")
                .await?
                .into_iter()
                .map(|url| if url.starts_with("http") { url } else { format!("http:{url}") })
                .collect::<Vec<_>>();
            let sections = self.sections(&id).await?;
            metadata.insert("categories".into(), json!(categories));
            metadata.insert("page_url".into(), json!(page.url));
            metadata.insert("image_urls".into(), json!(images));
            metadata.insert("related_titles".into(), json!(links));
            metadata.insert("parent_id".into(), json!(page.parent_id));
            metadata.insert("references".into(), json!(references));
            metadata.insert("revision_id".into(), json!(page.revision_id));
            metadata.insert("sections".into(), json!(sections));
        }
        let mut document = Document::new(cut(&page.content, self.doc_content_chars_max));
        document.metadata = metadata;
        Ok(document)
    }

    /// The `field` of each item of the page's `key` list, following
    /// `continue` as the `wikipedia` package does.
    async fn list(
        &self,
        pageid: &str,
        params: &[(&str, &str)],
        key: &str,
        field: &str,
    ) -> Result<Vec<String>> {
        let mut items = Vec::new();
        let mut cont: Vec<(String, String)> = Vec::new();
        loop {
            let mut pairs: Vec<(&str, &str)> = vec![
                ("action", "query"),
                ("pageids", pageid),
                ("format", "json"),
                ("formatversion", "2"),
            ];
            pairs.extend_from_slice(params);
            pairs.extend(cont.iter().map(|(k, v)| (k.as_str(), v.as_str())));
            let reply = self.get(&pairs).await?;
            let list = reply.pointer("/query/pages/0").and_then(|p| p.get(key));
            for item in list.and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default() {
                if let Some(value) = item.get(field).and_then(Value::as_str) {
                    items.push(value.to_owned());
                }
            }
            match next(&reply) {
                Some(next) if next != cont => cont = next,
                _ => return Ok(items),
            }
        }
    }

    /// The URLs of the page's images, `page.images`.
    async fn image_urls(&self, pageid: &str) -> Result<Vec<String>> {
        let mut urls = Vec::new();
        let mut cont: Vec<(String, String)> = Vec::new();
        loop {
            let mut pairs: Vec<(&str, &str)> = vec![
                ("action", "query"),
                ("generator", "images"),
                ("gimlimit", "max"),
                ("prop", "imageinfo"),
                ("iiprop", "url"),
                ("pageids", pageid),
                ("format", "json"),
                ("formatversion", "2"),
            ];
            pairs.extend(cont.iter().map(|(k, v)| (k.as_str(), v.as_str())));
            let reply = self.get(&pairs).await?;
            let pages = reply.pointer("/query/pages").and_then(Value::as_array);
            for page in pages.map(Vec::as_slice).unwrap_or_default() {
                if let Some(url) = page.pointer("/imageinfo/0/url").and_then(Value::as_str) {
                    urls.push(url.to_owned());
                }
            }
            match next(&reply) {
                Some(next) if next != cont => cont = next,
                _ => return Ok(urls),
            }
        }
    }

    /// The titles of the page's sections, `page.sections`.
    async fn sections(&self, pageid: &str) -> Result<Vec<String>> {
        let reply = self
            .get(&[
                ("action", "parse"),
                ("prop", "sections"),
                ("pageid", pageid),
                ("format", "json"),
                ("formatversion", "2"),
            ])
            .await?;
        let sections = reply.pointer("/parse/sections").and_then(Value::as_array);
        Ok(sections
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .filter_map(|s| s.get("line").and_then(Value::as_str).map(str::to_owned))
            .collect())
    }
}

/// The `continue` parameters of a reply, if there are more.
fn next(reply: &Value) -> Option<Vec<(String, String)>> {
    let object = reply.get("continue")?.as_object()?;
    Some(
        object
            .iter()
            .map(|(k, v)| {
                let v = v.as_str().map_or_else(|| v.to_string(), str::to_owned);
                (k.clone(), v)
            })
            .collect(),
    )
}

/// Python's `text[:max]`.
fn cut(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

/// Wikipedia pages as documents, LangChain's `WikipediaRetriever`: the
/// documents of [`WikipediaAPIWrapper::load`].
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::retrievers::{WikipediaAPIWrapper, WikipediaRetriever};
/// use langchain_core::Retriever;
///
/// let retriever = WikipediaRetriever::new(WikipediaAPIWrapper::new()?.with_top_k_results(2));
/// let pages = retriever.retrieve("Rust (programming language)").await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct WikipediaRetriever {
    wrapper: WikipediaAPIWrapper,
}

impl WikipediaRetriever {
    /// A retriever over this wrapper.
    pub fn new(wrapper: WikipediaAPIWrapper) -> Self {
        Self { wrapper }
    }
}

#[async_trait]
impl Retriever for WikipediaRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        self.wrapper.load(query).await
    }
}
