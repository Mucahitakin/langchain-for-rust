//! The pages of a sitemap, like `SitemapLoader` of LangChain JS.

use std::collections::{HashSet, VecDeque};
use std::io::Read as _;

use async_trait::async_trait;
use flate2::read::GzDecoder;
use futures::stream::{self, BoxStream, StreamExt, TryStreamExt};
use langchain_core::{BaseLoader, Document, Error, Result};
use langchain_document_loaders::Limits;
use regex::{Regex, RegexBuilder};
use url::Url;

use super::common::{DEFAULT_CONCURRENCY, DEFAULT_MAX_DOCUMENTS, concurrency, finish};
use super::fetcher::WebFetcher;
use super::web_base::page_document;
use super::xml::parse_records;

/// Media types accepted for sitemaps.
pub(crate) const SITEMAP_TYPES: &[&str] = &[
    "application/xml",
    "text/xml",
    "application/gzip",
    "application/x-gzip",
    "application/octet-stream",
    "text/plain",
];
/// Most entries in one sitemap file, as the sitemap protocol allows.
const MAX_ENTRIES: usize = 50_000;
/// Largest sitemap after decompression, as the sitemap protocol allows.
const MAX_SITEMAP_BYTES: u64 = 50 * 1024 * 1024;

/// One `<url>` of a sitemap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) loc: String,
    lastmod: Option<String>,
    changefreq: Option<String>,
    priority: Option<String>,
}

/// Loads the pages listed in a sitemap (`<urlset>`), or in the sitemaps of a
/// sitemap index (`<sitemapindex>`, followed up to two levels deep). Gzipped
/// sitemaps (`.xml.gz`) are decompressed. URLs can be filtered with regular
/// expressions ([`with_filter_urls`](Self::with_filter_urls), like
/// `filterUrls` in LangChain JS) or prefixes, and are deduplicated.
///
/// Each page becomes one document like those of
/// [`WebBaseLoader`](super::WebBaseLoader), with the sitemap's `lastmod`,
/// `changefreq` and `priority` added to the metadata when present. With
/// [`only_urls`](Self::only_urls) no page is fetched: each URL becomes a
/// document with empty content and the metadata `source` (the URL) and the
/// sitemap fields, like `parseSitemap` in LangChain JS.
///
/// Bounds: at most 1000 URLs ([`with_max_urls`](Self::with_max_urls)),
/// 100 sitemap files and 50 000 entries or 50 MiB (decompressed) per
/// sitemap; XML with a document type declaration is refused. Sitemaps and
/// pages are fetched by a [`WebFetcher`], which refuses private networks.
/// A failing page or child sitemap ends the load unless
/// [`continue_on_failure`](Self::continue_on_failure) is set.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::SitemapLoader;
/// use langchain_core::BaseLoader;
///
/// let loader = SitemapLoader::new("https://example.com/sitemap.xml")?
///     .with_filter_urls(["^https://example\\.com/docs/"])?
///     .with_max_urls(50);
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct SitemapLoader {
    url: String,
    fetcher: WebFetcher,
    filters: Vec<Regex>,
    prefixes: Vec<String>,
    max_urls: usize,
    max_sitemaps: usize,
    max_index_depth: usize,
    only_urls: bool,
    concurrency: usize,
    continue_on_failure: bool,
    max_documents: usize,
    limits: Limits,
}

impl SitemapLoader {
    /// Loads the sitemap at `url` with a default [`WebFetcher`].
    pub fn new(url: impl Into<String>) -> Result<Self> {
        Ok(Self {
            url: url.into(),
            fetcher: WebFetcher::new()?,
            filters: Vec::new(),
            prefixes: Vec::new(),
            max_urls: 1000,
            max_sitemaps: 100,
            max_index_depth: 2,
            only_urls: false,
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

    /// Keeps only URLs that match one of these regular expressions (or one
    /// of the [prefixes](Self::with_url_prefixes)), searched anywhere in the
    /// URL unless anchored. An invalid expression is an error.
    pub fn with_filter_urls<I, S>(mut self, patterns: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for pattern in patterns {
            let regex = RegexBuilder::new(pattern.as_ref())
                .size_limit(1 << 20)
                .build()
                .map_err(|error| Error::Config(format!("invalid URL filter: {error}")))?;
            self.filters.push(regex);
        }
        Ok(self)
    }

    /// Keeps only URLs that start with one of these prefixes (or match one
    /// of the [filters](Self::with_filter_urls)).
    #[must_use]
    pub fn with_url_prefixes<I, S>(mut self, prefixes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.prefixes.extend(prefixes.into_iter().map(Into::into));
        self
    }

    /// Loads at most `max` URLs (1000 by default).
    #[must_use]
    pub fn with_max_urls(mut self, max: usize) -> Self {
        self.max_urls = max;
        self
    }

    /// Reads at most `max` sitemap files, the index included (100 by
    /// default).
    #[must_use]
    pub fn with_max_sitemaps(mut self, max: usize) -> Self {
        self.max_sitemaps = max.max(1);
        self
    }

    /// Follows sitemap indexes `depth` levels deep (2 by default).
    #[must_use]
    pub fn with_max_index_depth(mut self, depth: usize) -> Self {
        self.max_index_depth = depth;
        self
    }

    /// Returns the URLs of the sitemap as documents without fetching them.
    #[must_use]
    pub fn only_urls(mut self, only_urls: bool) -> Self {
        self.only_urls = only_urls;
        self
    }

    /// Fetches up to `concurrency` pages at once (4 by default, at most 64).
    #[must_use]
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = super::common::concurrency(concurrency);
        self
    }

    /// Skips pages and child sitemaps that fail to load instead of ending
    /// the load. The first sitemap must always load.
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

    fn keeps(&self, url: &str) -> bool {
        (self.filters.is_empty() && self.prefixes.is_empty())
            || self.filters.iter().any(|regex| regex.is_match(url))
            || self.prefixes.iter().any(|prefix| url.starts_with(prefix.as_str()))
    }

    /// The URLs of the sitemap and the sitemaps it points to, breadth first.
    async fn entries(&self) -> Result<Vec<Entry>> {
        let mut queue = VecDeque::from([(self.url.clone(), 0usize)]);
        let mut seen_sitemaps = HashSet::from([self.url.clone()]);
        let mut seen_urls = HashSet::new();
        let mut entries = Vec::new();
        let mut read = 0usize;
        while let Some((sitemap, depth)) = queue.pop_front() {
            if entries.len() >= self.max_urls || read >= self.max_sitemaps {
                break;
            }
            read += 1;
            let parsed = match self.fetch_sitemap(&sitemap).await {
                Ok(parsed) => parsed,
                Err(_) if self.continue_on_failure && depth > 0 => continue,
                Err(error) => return Err(error),
            };
            match parsed {
                Sitemap::Index(children) => {
                    if depth >= self.max_index_depth {
                        continue;
                    }
                    for child in children {
                        if seen_sitemaps.insert(child.clone()) {
                            queue.push_back((child, depth + 1));
                        }
                    }
                }
                Sitemap::Urls(urls) => {
                    for entry in urls {
                        if entries.len() >= self.max_urls {
                            break;
                        }
                        if self.keeps(&entry.loc) && seen_urls.insert(entry.loc.clone()) {
                            entries.push(entry);
                        }
                    }
                }
            }
        }
        Ok(entries)
    }

    async fn fetch_sitemap(&self, url: &str) -> Result<Sitemap> {
        let page = self.fetcher.fetch_accepting(url, SITEMAP_TYPES).await?;
        let gzipped = page.body.starts_with(&[0x1f, 0x8b]);
        let xml = if gzipped { gunzip(&page.body, url)? } else { page.body };
        parse_sitemap(&xml, url)
    }

    async fn load_entry(&self, entry: Entry) -> Result<Option<Document>> {
        let loaded = async {
            let page = self.fetcher.fetch(&entry.loc).await?;
            page_document(page, entry.loc.clone(), self.limits).await
        };
        match loaded.await {
            Ok(document) => Ok(Some(with_entry_metadata(document, &entry))),
            Err(_) if self.continue_on_failure => Ok(None),
            Err(error) => Err(error),
        }
    }
}

#[async_trait]
impl BaseLoader for SitemapLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let entries = stream::once(self.entries())
            .map_ok(|entries| stream::iter(entries.into_iter().map(Ok)))
            .try_flatten();
        if self.only_urls {
            let documents = entries.map_ok(|entry| {
                with_entry_metadata(
                    Document::new("").with_metadata("source", entry.loc.clone()),
                    &entry,
                )
            });
            return finish(documents, self.max_documents);
        }
        let pages = entries
            .map(move |entry| async move {
                match entry {
                    Ok(entry) => self.load_entry(entry).await,
                    Err(error) => Err(error),
                }
            })
            .buffered(concurrency(self.concurrency))
            .filter_map(|loaded| async move { loaded.transpose() });
        finish(pages, self.max_documents)
    }
}

fn with_entry_metadata(mut document: Document, entry: &Entry) -> Document {
    for (name, value) in [
        ("lastmod", &entry.lastmod),
        ("changefreq", &entry.changefreq),
        ("priority", &entry.priority),
    ] {
        if let Some(value) = value {
            document = document.with_metadata(name, value.clone());
        }
    }
    document
}

/// What a sitemap file lists.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Sitemap {
    /// The `<loc>` of each `<sitemap>` of a `<sitemapindex>`.
    Index(Vec<String>),
    /// The `<url>`s of a `<urlset>`.
    Urls(Vec<Entry>),
}

pub(crate) fn gunzip(data: &[u8], url: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    GzDecoder::new(data)
        .take(MAX_SITEMAP_BYTES + 1)
        .read_to_end(&mut out)
        .map_err(|error| Error::Parse(format!("the sitemap {url} is not valid gzip: {error}")))?;
    if out.len() as u64 > MAX_SITEMAP_BYTES {
        return Err(Error::LimitExceeded(format!(
            "the sitemap {url} is larger than {MAX_SITEMAP_BYTES} bytes"
        )));
    }
    Ok(out)
}

/// Reads a sitemap or sitemap index. Entries whose `<loc>` is not an http(s)
/// URL are dropped.
pub(crate) fn parse_sitemap(xml: &[u8], url: &str) -> Result<Sitemap> {
    let what = format!("the sitemap {url}");
    let parsed = parse_records(xml, &["url", "sitemap"], MAX_ENTRIES, &what)?;
    let valid = |loc: &str| {
        Url::parse(loc).ok().filter(|u| matches!(u.scheme(), "http" | "https")).is_some()
    };
    let field =
        |record: &std::collections::HashMap<String, String>, name: &str| record.get(name).cloned();
    match parsed.root.as_str() {
        "sitemapindex" => Ok(Sitemap::Index(
            parsed
                .records
                .iter()
                .filter_map(|record| field(record, "loc"))
                .filter(|loc| valid(loc))
                .collect(),
        )),
        "urlset" => Ok(Sitemap::Urls(
            parsed
                .records
                .iter()
                .filter_map(|record| {
                    let loc = field(record, "loc").filter(|loc| valid(loc))?;
                    Some(Entry {
                        loc,
                        lastmod: field(record, "lastmod"),
                        changefreq: field(record, "changefreq"),
                        priority: field(record, "priority"),
                    })
                })
                .collect(),
        )),
        other => Err(Error::Parse(format!("{what} is not a sitemap (root element <{other}>)"))),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::GzEncoder;

    use super::*;

    #[test]
    fn parses_url_sets_and_indexes() {
        let urlset = br#"<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"
        xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">
  <url>
    <loc>https://example.com/a?x=1&amp;y=2</loc>
    <lastmod>2024-01-02</lastmod>
    <changefreq>weekly</changefreq>
    <priority>0.8</priority>
    <image:image><image:loc>https://example.com/i.png</image:loc></image:image>
  </url>
  <url><loc>  https://example.com/b  </loc></url>
  <url><loc>javascript:alert(1)</loc></url>
  <url><lastmod>2024-01-01</lastmod></url>
</urlset>"#;
        let urls = match parse_sitemap(urlset, "s").unwrap() {
            Sitemap::Urls(urls) => urls,
            Sitemap::Index(_) => Vec::new(),
        };
        assert_eq!(urls.len(), 2);
        assert_eq!(urls[0].loc, "https://example.com/a?x=1&y=2");
        assert_eq!(urls[0].lastmod.as_deref(), Some("2024-01-02"));
        assert_eq!(urls[0].priority.as_deref(), Some("0.8"));
        assert_eq!(urls[1].loc, "https://example.com/b");
        assert_eq!(urls[1].changefreq, None);

        let index = br#"<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap><loc>https://example.com/s1.xml</loc><lastmod>2024</lastmod></sitemap>
  <sitemap><loc>https://example.com/s2.xml.gz</loc></sitemap>
</sitemapindex>"#;
        assert_eq!(
            parse_sitemap(index, "s").unwrap(),
            Sitemap::Index(vec![
                "https://example.com/s1.xml".into(),
                "https://example.com/s2.xml.gz".into()
            ])
        );
    }

    #[test]
    fn refuses_malformed_sitemaps() {
        for bad in [
            &b"<urlset><url><loc>https://a/</loc></urlset>"[..],
            b"<html><body>not a sitemap</body></html>",
            b"<?xml version=\"1.0\"?><!DOCTYPE urlset [<!ENTITY x SYSTEM \"file:///etc/passwd\">]><urlset><url><loc>&x;</loc></url></urlset>",
            b"\xff\xfe<urlset/>",
            b"",
        ] {
            assert!(parse_sitemap(bad, "s").is_err(), "{}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn decompresses_with_a_bound() {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(b"<urlset/>").unwrap();
        let gz = encoder.finish().unwrap();
        assert_eq!(gunzip(&gz, "s").unwrap(), b"<urlset/>");
        assert!(gunzip(b"\x1f\x8bnot gzip", "s").is_err());
    }
}
