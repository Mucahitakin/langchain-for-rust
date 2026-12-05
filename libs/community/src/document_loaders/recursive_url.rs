//! A breadth-first crawl from a start URL, like `RecursiveUrlLoader` of
//! LangChain JS.

use std::collections::HashSet;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use html_links::links;
use langchain_core::{BaseLoader, Document, Error, Result};
use langchain_document_loaders::Limits;
use url::Url;

use super::common::{DEFAULT_CONCURRENCY, DEFAULT_MAX_DOCUMENTS, concurrency, finish};
use super::fetcher::{FetchedPage, WebFetcher};
use super::web_base::{is_html, page_document_now};

/// Crawls a site breadth first from a start URL and loads every page found,
/// one document per page like those of [`WebBaseLoader`](super::WebBaseLoader)
/// (metadata `source`, `title`, `language`).
///
/// Links come from the `href` of `<a>` elements (resolved against the page's
/// URL or its `<base href>`), without their `#fragment`; each URL is
/// visited once. The start page is depth 0, and links are followed up to
/// [`max_depth`](Self::with_max_depth) (2 by default). With
/// [`prevent_outside`](Self::prevent_outside) (the default) only URLs of the
/// start URL's origin under its directory are visited (for
/// `https://example.com/docs/intro.html`, those starting with
/// `https://example.com/docs/`); URLs starting with one of the
/// [`exclude_dirs`](Self::with_exclude_dirs) are never visited.
///
/// At most 100 pages are visited ([`with_max_pages`](Self::with_max_pages)),
/// up to 4 at once. Pages are fetched by a [`WebFetcher`], which refuses
/// private networks; a redirect that leaves the allowed URLs is not loaded.
/// Pages that fail to load (broken links, unsupported content types) are
/// skipped unless [`continue_on_failure`](Self::continue_on_failure) is
/// turned off, in which case the first one ends the load. The crawl is a
/// loop over levels, not a recursion.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::RecursiveUrlLoader;
/// use langchain_core::BaseLoader;
///
/// let loader = RecursiveUrlLoader::new("https://example.com/docs/")?
///     .with_max_depth(3)
///     .with_exclude_dirs(["https://example.com/docs/api/"]);
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct RecursiveUrlLoader {
    url: String,
    fetcher: WebFetcher,
    max_depth: usize,
    prevent_outside: bool,
    exclude_dirs: Vec<String>,
    max_pages: usize,
    concurrency: usize,
    continue_on_failure: bool,
    max_documents: usize,
    limits: Limits,
}

/// The state between two levels of the crawl.
struct Crawl {
    level: Vec<Url>,
    depth: usize,
    seen: HashSet<String>,
    /// URLs queued so far, the start included.
    queued: usize,
}

impl RecursiveUrlLoader {
    /// Crawls from `url` with a default [`WebFetcher`].
    pub fn new(url: impl Into<String>) -> Result<Self> {
        Ok(Self {
            url: url.into(),
            fetcher: WebFetcher::new()?,
            max_depth: 2,
            prevent_outside: true,
            exclude_dirs: Vec::new(),
            max_pages: 100,
            concurrency: DEFAULT_CONCURRENCY,
            continue_on_failure: true,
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

    /// Follows links `depth` levels from the start page (2 by default; 0
    /// loads only the start page).
    #[must_use]
    pub fn with_max_depth(mut self, depth: usize) -> Self {
        self.max_depth = depth;
        self
    }

    /// Whether to stay on the start URL's origin and directory (`true` by
    /// default).
    #[must_use]
    pub fn prevent_outside(mut self, prevent_outside: bool) -> Self {
        self.prevent_outside = prevent_outside;
        self
    }

    /// Never visits URLs that start with one of these prefixes.
    #[must_use]
    pub fn with_exclude_dirs<I, S>(mut self, prefixes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.exclude_dirs.extend(prefixes.into_iter().map(Into::into));
        self
    }

    /// Visits at most `max` pages, the start page included (100 by default).
    #[must_use]
    pub fn with_max_pages(mut self, max: usize) -> Self {
        self.max_pages = max.max(1);
        self
    }

    /// Fetches up to `concurrency` pages at once (4 by default, at most 64).
    #[must_use]
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = super::common::concurrency(concurrency);
        self
    }

    /// Whether to skip pages that fail to load (`true` by default) instead
    /// of ending the load.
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

    fn start(&self) -> Result<Url> {
        let url = Url::parse(self.url.trim())
            .map_err(|error| Error::InvalidInput(format!("the start URL is not valid: {error}")))?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(Error::InvalidInput("the start URL must use http or https".into()));
        }
        Ok(normalize(url))
    }

    /// The prefix URLs must have with `prevent_outside`: the start URL up to
    /// the last `/` of its path.
    fn scope(start: &Url) -> String {
        let mut scope = start.clone();
        scope.set_query(None);
        let path = scope.path();
        let directory = path.rfind('/').map_or("/", |end| &path[..=end]).to_owned();
        scope.set_path(&directory);
        scope.to_string()
    }

    fn allowed(&self, url: &Url, scope: &str) -> bool {
        let text = url.as_str();
        if self.exclude_dirs.iter().any(|prefix| text.starts_with(prefix.as_str())) {
            return false;
        }
        !self.prevent_outside || text.starts_with(scope)
    }

    /// Loads one page and returns its document and links; `None` for a page
    /// skipped after a failure or a redirect out of scope.
    async fn visit(&self, url: Url, scope: &str) -> Result<Option<(Document, Vec<Url>)>> {
        let loaded = async {
            let page = self.fetcher.fetch(url.as_str()).await?;
            let landed = Url::parse(&page.url).map(normalize).unwrap_or_else(|_| url.clone());
            if !self.allowed(&landed, scope) {
                return Ok(None);
            }
            let limits = self.limits;
            let source = url.to_string();
            let parsed =
                tokio::task::spawn_blocking(move || parse_page(page, landed, source, limits))
                    .await
                    .map_err(|error| {
                        Error::InvalidInput(format!("the parser task failed: {error}"))
                    })?;
            parsed.map(Some)
        };
        match loaded.await {
            Ok(visited) => Ok(visited),
            Err(_) if self.continue_on_failure => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// One level of the crawl: its documents, and the next level unless the
    /// crawl is over.
    async fn step(&self, mut crawl: Crawl, scope: &str) -> (Vec<Result<Document>>, Option<Crawl>) {
        let level = std::mem::take(&mut crawl.level);
        let visited: Vec<_> = stream::iter(level)
            .map(|url| self.visit(url, scope))
            .buffered(concurrency(self.concurrency))
            .collect()
            .await;
        let mut documents = Vec::new();
        for result in visited {
            match result {
                Ok(Some((document, found))) => {
                    documents.push(Ok(document));
                    if crawl.depth >= self.max_depth {
                        continue;
                    }
                    for link in found {
                        if crawl.queued >= self.max_pages {
                            break;
                        }
                        if self.allowed(&link, scope) && crawl.seen.insert(link.to_string()) {
                            crawl.level.push(link);
                            crawl.queued += 1;
                        }
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    documents.push(Err(error));
                    return (documents, None);
                }
            }
        }
        crawl.depth += 1;
        let next = (!crawl.level.is_empty()).then_some(crawl);
        (documents, next)
    }
}

#[async_trait]
impl BaseLoader for RecursiveUrlLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let start = match self.start() {
            Ok(start) => start,
            Err(error) => return stream::once(async { Err(error) }).boxed(),
        };
        let scope = Self::scope(&start);
        let crawl = Crawl {
            seen: HashSet::from([start.to_string()]),
            level: vec![start],
            depth: 0,
            queued: 1,
        };
        let levels = stream::unfold((Some(crawl), scope), move |(state, scope)| async move {
            let crawl = state?;
            let (documents, next) = self.step(crawl, &scope).await;
            Some((stream::iter(documents), (next, scope)))
        });
        finish(levels.flatten(), self.max_documents)
    }
}

/// The URL without its fragment, so `a#x` and `a#y` are one page.
fn normalize(mut url: Url) -> Url {
    url.set_fragment(None);
    url
}

/// The document of a page and, for HTML, its links.
fn parse_page(
    page: FetchedPage,
    landed: Url,
    source: String,
    limits: Limits,
) -> Result<(Document, Vec<Url>)> {
    let html = is_html(&page);
    // The document comes first: it checks the size and nesting depth before
    // the page is parsed for links.
    let body = html.then(|| page.body.clone());
    let document = page_document_now(page, source, limits)?;
    let found = match body {
        Some(body) => links(&body, &landed),
        None => Vec::new(),
    };
    Ok((document, found))
}

/// Link extraction from HTML.
mod html_links {
    use scraper::{Html, Node};
    use url::Url;

    /// Most links taken from one page.
    const MAX_LINKS: usize = 10_000;

    /// The http(s) targets of the `<a href>` elements of `html`, resolved
    /// against its `<base href>` or `page`, without fragments, in document
    /// order and without repeats. The tree is walked without recursion.
    pub(super) fn links(html: &[u8], page: &Url) -> Vec<Url> {
        let document = Html::parse_document(&String::from_utf8_lossy(html));
        let elements = || {
            document.tree.nodes().filter_map(|node| match node.value() {
                Node::Element(element) => Some(element),
                _ => None,
            })
        };
        let base = elements()
            .find(|element| element.name() == "base")
            .and_then(|element| element.attr("href"))
            .and_then(|href| page.join(href.trim()).ok())
            .unwrap_or_else(|| page.clone());
        let mut seen = std::collections::HashSet::new();
        let mut found = Vec::new();
        for element in elements().filter(|element| element.name() == "a") {
            let Some(href) = element.attr("href") else { continue };
            let Ok(mut link) = base.join(href.trim()) else { continue };
            if !matches!(link.scheme(), "http" | "https") {
                continue;
            }
            link.set_fragment(None);
            if seen.insert(link.to_string()) {
                found.push(link);
                if found.len() >= MAX_LINKS {
                    break;
                }
            }
        }
        found
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn extracts_links() {
        let page = Url::parse("https://example.com/docs/a.html").unwrap();
        let html = br##"<html><body>
<a href="b.html#part">B</a> <a href="/docs/c/">C</a> <a href="b.html">again</a>
<a href="mailto:x@example.com">mail</a> <a href="javascript:void(0)">js</a>
<a href="https://other.org/">other</a> <a>no href</a> <a href="#top">top</a>
</body></html>"##;
        let found: Vec<String> = links(html, &page).iter().map(Url::to_string).collect();
        assert_eq!(
            found,
            [
                "https://example.com/docs/b.html",
                "https://example.com/docs/c/",
                "https://other.org/",
                "https://example.com/docs/a.html",
            ]
        );
        let based = br#"<head><base href="https://example.com/v2/"></head><a href="x">x</a>"#;
        let found = links(based, &page);
        assert_eq!(found[0].as_str(), "https://example.com/v2/x");
    }

    #[test]
    fn scopes_to_the_start_directory() {
        let loader = RecursiveUrlLoader::new("https://example.com/docs/intro.html?x=1")
            .unwrap()
            .with_exclude_dirs(["https://example.com/docs/private/"]);
        let start = loader.start().unwrap();
        let scope = RecursiveUrlLoader::scope(&start);
        assert_eq!(scope, "https://example.com/docs/");
        let allowed = |url: &str| loader.allowed(&Url::parse(url).unwrap(), &scope);
        assert!(allowed("https://example.com/docs/a/b"));
        assert!(!allowed("https://example.com/blog/"));
        assert!(!allowed("http://example.com/docs/a"));
        assert!(!allowed("https://example.com.evil.org/docs/"));
        assert!(!allowed("https://example.com/docs/private/x"));
        let open = loader.clone().prevent_outside(false);
        assert!(open.allowed(&Url::parse("https://other.org/").unwrap(), &scope));
        assert!(RecursiveUrlLoader::new("ftp://example.com/").unwrap().start().is_err());
    }
}
