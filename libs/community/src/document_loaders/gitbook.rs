//! GitBook sites, like `GitbookLoader` of LangChain Python: one page, or
//! every page listed in the site's sitemap.

use std::collections::HashSet;
use std::future::Future;
use std::pin::Pin;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt, TryStreamExt};
use langchain_core::{BaseLoader, Document, Error, Result};
use scraper::{ElementRef, Html, Node, Selector};

use super::common::{DEFAULT_CONCURRENCY, DEFAULT_MAX_DOCUMENTS, concurrency, finish};
use super::fetcher::WebFetcher;
use super::sitemap::{SITEMAP_TYPES, Sitemap, gunzip, parse_sitemap};

/// Elements whose text `get_text` of BeautifulSoup leaves out.
const HIDDEN: &[&str] = &["script", "style", "template"];

/// Loads a GitBook page, or all pages of a GitBook site, as LangChain
/// Python's `GitbookLoader` does.
///
/// Each page becomes one document whose text is the text of the page's
/// first `content_selector` element (`main` by default), its text pieces
/// joined by line breaks and trimmed, like BeautifulSoup's
/// `get_text(separator="\n").strip()`; pages without that element are
/// skipped. Metadata: `source` (the page URL) and `title` (the text of the
/// first `<h1>` in the content, or empty).
///
/// With `load_all_paths`, the sitemap (`{base_url}/sitemap.xml`, or
/// [`with_sitemap_url`](Self::with_sitemap_url)) is read, sitemap indexes
/// are followed depth first, and every listed page is loaded in sitemap
/// order. As in Python, only URLs whose host (`netloc`) is in the allowed
/// domains are fetched — by default the host of `web_page` — and others are
/// skipped; a start URL outside them is refused when the loader is created.
///
/// Pages and sitemaps are fetched by a [`WebFetcher`], which also refuses
/// private networks. A failing child sitemap or page ends the load unless
/// [`continue_on_failure`](Self::continue_on_failure) is set; the start page
/// or sitemap failing always does. At most 100 sitemaps and 10 000 pages
/// are read ([`with_max_sitemaps`](Self::with_max_sitemaps),
/// [`with_max_urls`](Self::with_max_urls)).
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::GitbookLoader;
/// use langchain_core::BaseLoader;
///
/// let loader = GitbookLoader::new("https://docs.gitbook.com", true, None)?;
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct GitbookLoader {
    web_page: String,
    load_all_paths: bool,
    base_url: String,
    content_selector: String,
    selector: Selector,
    continue_on_failure: bool,
    sitemap_url: Option<String>,
    allowed_domains: HashSet<String>,
    fetcher: WebFetcher,
    concurrency: usize,
    max_sitemaps: usize,
    max_urls: usize,
    max_documents: usize,
}

impl GitbookLoader {
    /// Loads `web_page`, or with `load_all_paths` every page of the sitemap
    /// at `{base_url}/sitemap.xml` (`base_url` defaults to `web_page`).
    pub fn new(web_page: &str, load_all_paths: bool, base_url: Option<&str>) -> Result<Self> {
        let base_url = base_url.unwrap_or(web_page);
        let base_url = base_url.strip_suffix('/').unwrap_or(base_url).to_owned();
        let allowed_domains =
            netloc(web_page).filter(|n| !n.is_empty()).map(str::to_owned).into_iter().collect();
        let loader = Self {
            web_page: web_page.to_owned(),
            load_all_paths,
            base_url,
            content_selector: "main".into(),
            selector: selector("main")?,
            continue_on_failure: false,
            sitemap_url: None,
            allowed_domains,
            fetcher: WebFetcher::new()?,
            concurrency: DEFAULT_CONCURRENCY,
            max_sitemaps: 100,
            max_urls: 10_000,
            max_documents: DEFAULT_MAX_DOCUMENTS,
        };
        loader.check_start()
    }

    /// The CSS selector of the content (`main` by default; Python's
    /// `content_selector`, a tag name there, is a CSS selector here).
    pub fn with_content_selector(mut self, content_selector: &str) -> Result<Self> {
        self.selector = selector(content_selector)?;
        self.content_selector = content_selector.to_owned();
        Ok(self)
    }

    /// Reads this sitemap instead of `{base_url}/sitemap.xml`.
    pub fn with_sitemap_url(mut self, sitemap_url: impl Into<String>) -> Result<Self> {
        self.sitemap_url = Some(sitemap_url.into());
        self.check_start()
    }

    /// The hosts (`netloc`s, with the port when the URLs have one, such as
    /// `docs.example.com`) pages and sitemaps may be fetched from, instead
    /// of the host of `web_page`.
    pub fn with_allowed_domains<I, S>(mut self, domains: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_domains = domains.into_iter().map(Into::into).collect();
        self.check_start()
    }

    /// Skips child sitemaps and pages that fail to load instead of ending
    /// the load.
    #[must_use]
    pub fn continue_on_failure(mut self, continue_on_failure: bool) -> Self {
        self.continue_on_failure = continue_on_failure;
        self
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

    /// Reads at most `max` sitemap files (100 by default).
    #[must_use]
    pub fn with_max_sitemaps(mut self, max: usize) -> Self {
        self.max_sitemaps = max.max(1);
        self
    }

    /// Loads at most `max` pages of the sitemap (10 000 by default).
    #[must_use]
    pub fn with_max_urls(mut self, max: usize) -> Self {
        self.max_urls = max;
        self
    }

    /// Returns at most `max` documents (10 000 by default).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    /// The page, or the sitemap, the load starts from.
    pub fn start_url(&self) -> String {
        if self.load_all_paths {
            self.sitemap_url.clone().unwrap_or_else(|| format!("{}/sitemap.xml", self.base_url))
        } else {
            self.web_page.clone()
        }
    }

    fn check_start(self) -> Result<Self> {
        let start = self.start_url();
        if !self.is_url_allowed(&start) {
            let mut domains: Vec<&String> = self.allowed_domains.iter().collect();
            domains.sort();
            return Err(Error::InvalidInput(format!(
                "Domain in {start} is not in the allowed domains list: {domains:?}"
            )));
        }
        Ok(self)
    }

    /// Whether `url` is http(s) on an allowed host.
    fn is_url_allowed(&self, url: &str) -> bool {
        let scheme_ok = url.starts_with("http://") || url.starts_with("https://");
        scheme_ok && netloc(url).is_some_and(|n| !n.is_empty() && self.allowed_domains.contains(n))
    }

    async fn sitemap(&self, url: &str) -> Result<Sitemap> {
        let page = self.fetcher.fetch_accepting(url, SITEMAP_TYPES).await?;
        let gzipped = page.body.starts_with(&[0x1f, 0x8b]);
        let xml = if gzipped { gunzip(&page.body, url)? } else { page.body };
        parse_sitemap(&xml, url)
    }

    /// The content URLs of a sitemap, following indexes depth first.
    fn process<'a>(
        &'a self,
        sitemap: Sitemap,
        processed: &'a mut HashSet<String>,
        urls: &'a mut Vec<String>,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move {
            match sitemap {
                Sitemap::Urls(entries) => {
                    let room = self.max_urls.saturating_sub(urls.len());
                    urls.extend(entries.into_iter().take(room).map(|entry| entry.loc));
                }
                Sitemap::Index(children) => {
                    for child in children {
                        if !self.is_url_allowed(&child) || processed.contains(&child) {
                            continue;
                        }
                        if processed.len() >= self.max_sitemaps || urls.len() >= self.max_urls {
                            break;
                        }
                        processed.insert(child.clone());
                        match self.sitemap(&child).await {
                            Ok(sitemap) => self.process(sitemap, processed, urls).await?,
                            Err(_) if self.continue_on_failure => {}
                            Err(error) => return Err(error),
                        }
                    }
                }
            }
            Ok(())
        })
    }

    /// The pages to load, in order.
    async fn urls(&self) -> Result<Vec<String>> {
        if !self.load_all_paths {
            return Ok(vec![self.web_page.clone()]);
        }
        let start = self.start_url();
        let sitemap = self.sitemap(&start).await?;
        let mut processed = HashSet::from([start]);
        let mut urls = Vec::new();
        self.process(sitemap, &mut processed, &mut urls).await?;
        urls.retain(|url| self.is_url_allowed(url));
        Ok(urls)
    }

    async fn load_page(&self, url: String) -> Result<Option<Document>> {
        let page = match self.fetcher.fetch(&url).await {
            Ok(page) => page,
            Err(_) if self.continue_on_failure && self.load_all_paths => return Ok(None),
            Err(error) => return Err(error),
        };
        let selector = self.selector.clone();
        tokio::task::spawn_blocking(move || {
            page_document(&String::from_utf8_lossy(&page.body), &selector, url)
        })
        .await
        .map_err(|error| Error::InvalidInput(format!("the parser task failed: {error}")))
    }
}

#[async_trait]
impl BaseLoader for GitbookLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let pages = stream::once(self.urls())
            .map_ok(|urls| stream::iter(urls.into_iter().map(Ok)))
            .try_flatten()
            .map(move |url| async move {
                match url {
                    Ok(url) => self.load_page(url).await,
                    Err(error) => Err(error),
                }
            })
            .buffered(concurrency(self.concurrency))
            .filter_map(|loaded| async move { loaded.transpose() });
        finish(pages, self.max_documents)
    }
}

fn selector(css: &str) -> Result<Selector> {
    Selector::parse(css)
        .map_err(|_| Error::InvalidInput(format!("`{css}` is not a valid CSS selector")))
}

/// The `netloc` of a URL as Python's `urlparse` reads it: what follows
/// `//` up to the path, query or fragment.
fn netloc(url: &str) -> Option<&str> {
    let (_, rest) = url.split_once("://")?;
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    Some(&rest[..end])
}

/// The text pieces under `element` joined by `separator`, leaving out
/// scripts, styles and templates, like BeautifulSoup's `get_text`.
fn text_of(element: ElementRef<'_>, separator: &str) -> String {
    let mut pieces: Vec<&str> = Vec::new();
    for node in element.descendants() {
        let Node::Text(text) = node.value() else { continue };
        let hidden = node.ancestors().any(|ancestor| {
            ancestor.value().as_element().is_some_and(|e| HIDDEN.contains(&e.name()))
        });
        if !hidden {
            pieces.push(text);
        }
    }
    pieces.join(separator)
}

/// The document of a GitBook page, or `None` when it has no content
/// element.
fn page_document(html: &str, selector: &Selector, source: String) -> Option<Document> {
    let document = Html::parse_document(html);
    let content = document.select(selector).next()?;
    let text = text_of(content, "\n").trim().to_owned();
    let title = Selector::parse("h1")
        .ok()
        .and_then(|h1| content.select(&h1).next())
        .map(|h1| text_of(h1, ""))
        .unwrap_or_default();
    Some(Document::new(text).with_metadata("source", source).with_metadata("title", title))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn extracts_text_like_beautiful_soup() {
        let html = "<html><body><nav>menu</nav><main>\n<h1>Intro <b>here</b></h1>\n\
                    <p>First</p><script>x()</script><!-- c --><p>Second</p></main></body></html>";
        let document = page_document(html, &selector("main").unwrap(), "u".into()).unwrap();
        assert_eq!(document.page_content, "Intro \nhere\n\n\nFirst\nSecond");
        assert_eq!(document.metadata["title"], "Intro here");
        assert!(page_document("<p>no main</p>", &selector("main").unwrap(), "u".into()).is_none());
        assert_eq!(netloc("https://a.io:8080/x?y"), Some("a.io:8080"));
        assert_eq!(netloc("https://a.io"), Some("a.io"));
    }
}
