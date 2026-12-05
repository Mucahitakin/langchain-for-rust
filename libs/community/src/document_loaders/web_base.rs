//! Web pages as documents, like `CheerioWebBaseLoader` and
//! `HTMLWebBaseLoader` of LangChain JS.

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Result};
use langchain_document_loaders::{DocumentLoader, HtmlLoader, Limits};

use super::common::{DEFAULT_CONCURRENCY, DEFAULT_MAX_DOCUMENTS, concurrency, finish};
use super::fetcher::{FetchedPage, WebFetcher};

/// Loads web pages, one document per URL: the visible text of HTML pages
/// (scripts, styles and markup removed, as `HtmlLoader` of
/// `langchain-document-loaders` does), or the text of plain-text pages.
/// Metadata: `source` (the URL as given), and `title` and `language` (the
/// `lang` of `<html>`) when the page has them.
///
/// Pages are fetched by a [`WebFetcher`], which refuses private networks;
/// give one with [`with_fetcher`](Self::with_fetcher) to change its limits,
/// user agent or per-host politeness. Up to 4 pages are fetched at once and
/// documents come in the order of the URLs. A failing page ends the load
/// unless [`continue_on_failure`](Self::continue_on_failure) is set.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::WebBaseLoader;
/// use langchain_core::BaseLoader;
///
/// let loader = WebBaseLoader::new(["https://example.com/"])?;
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct WebBaseLoader {
    urls: Vec<String>,
    fetcher: WebFetcher,
    concurrency: usize,
    continue_on_failure: bool,
    max_documents: usize,
    limits: Limits,
}

impl WebBaseLoader {
    /// Loads `urls` with a default [`WebFetcher`].
    pub fn new<I, S>(urls: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Ok(Self {
            urls: urls.into_iter().map(Into::into).collect(),
            fetcher: WebFetcher::new()?,
            concurrency: DEFAULT_CONCURRENCY,
            continue_on_failure: false,
            max_documents: DEFAULT_MAX_DOCUMENTS,
            limits: Limits::default(),
        })
    }

    /// Fetches with `fetcher`.
    #[must_use]
    pub fn with_fetcher(mut self, fetcher: WebFetcher) -> Self {
        self.fetcher = fetcher;
        self
    }

    /// Fetches up to `concurrency` pages at once (4 by default, at most 64).
    #[must_use]
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = super::common::concurrency(concurrency);
        self
    }

    /// Skips pages that fail to load instead of ending the load.
    #[must_use]
    pub fn continue_on_failure(mut self, continue_on_failure: bool) -> Self {
        self.continue_on_failure = continue_on_failure;
        self
    }

    /// Returns at most `max` documents (10 000 by default).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    /// Limits of the HTML parser (such as nesting depth).
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    async fn load_url(&self, url: &str) -> Result<Option<Document>> {
        let loaded = async {
            let page = self.fetcher.fetch(url).await?;
            page_document(page, url.to_owned(), self.limits).await
        };
        match loaded.await {
            Ok(document) => Ok(Some(document)),
            Err(_) if self.continue_on_failure => Ok(None),
            Err(error) => Err(error),
        }
    }
}

#[async_trait]
impl BaseLoader for WebBaseLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let pages = stream::iter(&self.urls)
            .map(|url| self.load_url(url))
            .buffered(concurrency(self.concurrency))
            .filter_map(|loaded| async move { loaded.transpose() });
        finish(pages, self.max_documents)
    }
}

/// Whether a page is HTML: by its content type, or by its first bytes when
/// it has none.
pub(crate) fn is_html(page: &FetchedPage) -> bool {
    match page.content_type.as_deref() {
        Some(kind) => kind == "text/html" || kind == "application/xhtml+xml",
        None => {
            let start = String::from_utf8_lossy(&page.body[..page.body.len().min(512)])
                .trim_start()
                .to_ascii_lowercase();
            start.starts_with("<!doctype html") || start.starts_with("<html")
        }
    }
}

/// The document of a fetched page, parsed on Tokio's blocking pool.
pub(crate) async fn page_document(
    page: FetchedPage,
    source: String,
    limits: Limits,
) -> Result<Document> {
    tokio::task::spawn_blocking(move || page_document_now(page, source, limits)).await.map_err(
        |error| langchain_core::Error::InvalidInput(format!("the parser task failed: {error}")),
    )?
}

/// The document of a fetched page, parsed on the current thread.
pub(crate) fn page_document_now(
    page: FetchedPage,
    source: String,
    limits: Limits,
) -> Result<Document> {
    if is_html(&page) {
        let loader =
            HtmlLoader::from_bytes(page.body).with_source_name(source.clone()).with_limits(limits);
        let mut documents = loader.load()?;
        return Ok(documents
            .pop()
            .unwrap_or_else(|| Document::new("").with_metadata("source", source)));
    }
    let text = String::from_utf8_lossy(&page.body).into_owned();
    Ok(Document::new(text).with_metadata("source", source))
}
