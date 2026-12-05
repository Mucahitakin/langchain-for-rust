//! The pages of a Confluence space, like `ConfluencePagesLoader` of
//! LangChain JS, over the Confluence REST API
//! (`GET /rest/api/content?spaceKey=…&expand=body.storage,version`).

use std::fmt;

use async_trait::async_trait;
use futures::stream::{BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Error, Result};
use langchain_document_loaders::Limits;
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;

use super::atlassian::AtlassianAuth;
use super::common::{
    DEFAULT_CONCURRENCY, DEFAULT_MAX_DOCUMENTS, finish, html_to_text, paginate, percent_encode,
    query_string,
};

const PROVIDER: &str = "confluence";
/// Most pages Confluence Cloud returns in one request with bodies expanded.
const MAX_PAGE_SIZE: usize = 250;

/// Loads the pages of one Confluence space, one document per page: the
/// title, a blank line and the text of the page's body in storage format
/// (XHTML, converted to text by the HTML loader of
/// `langchain-document-loaders`; macros keep only their text, and code in
/// `CDATA` sections is dropped). Attachments are not loaded.
///
/// Pages are listed 25 at a time (`limit` and `start`, following
/// `_links.next`) and streamed by [`lazy_load`](BaseLoader::lazy_load).
///
/// Metadata: `id`, `title`, `url` (`{base_url}/spaces/{space}/pages/{id}`,
/// as LangChain JS builds it), `space`, `status`, `type`, `version` (its
/// number), `updated_at` and `updated_by` when Confluence reports them.
///
/// `base_url` is the root of the REST API: `https://{site}.atlassian.net/wiki`
/// for Confluence Cloud, the server address for Data Center. See
/// [`AtlassianAuth`] for credentials.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::{AtlassianAuth, ConfluencePagesLoader};
/// use langchain_core::{BaseLoader, SecretString};
///
/// let auth = AtlassianAuth::basic("me@example.com", SecretString::from_env("CONFLUENCE_API_TOKEN")?);
/// let loader = ConfluencePagesLoader::new("https://example.atlassian.net/wiki", "ENG", &auth)?;
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ConfluencePagesLoader {
    http: HttpClient,
    base_url: String,
    space_key: String,
    page_size: usize,
    expand: String,
    concurrency: usize,
    max_documents: usize,
    limits: Limits,
}

impl fmt::Debug for ConfluencePagesLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConfluencePagesLoader")
            .field("base_url", &self.base_url)
            .field("space_key", &self.space_key)
            .field("page_size", &self.page_size)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct Listing {
    #[serde(default)]
    results: Vec<Page>,
    #[serde(rename = "_links", default)]
    links: Links,
}

#[derive(Default, Deserialize)]
struct Links {
    next: Option<String>,
}

#[derive(Deserialize)]
struct Page {
    id: String,
    title: Option<String>,
    status: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    body: Option<Body>,
    version: Option<Version>,
}

#[derive(Deserialize)]
struct Body {
    storage: Option<Storage>,
}

#[derive(Deserialize)]
struct Storage {
    value: Option<String>,
}

#[derive(Deserialize)]
struct Version {
    number: Option<u64>,
    when: Option<String>,
    by: Option<User>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct User {
    display_name: Option<String>,
}

impl ConfluencePagesLoader {
    /// Loads the pages of the space `space_key` of the Confluence at
    /// `base_url` (see the type documentation).
    pub fn new(base_url: &str, space_key: &str, auth: &AtlassianAuth) -> Result<Self> {
        Self::with_config(HttpConfig::new(base_url), space_key, auth)
    }

    /// Uses other limits; `config.base_url` is the REST API root, such as
    /// `https://example.atlassian.net/wiki`.
    pub fn with_config(config: HttpConfig, space_key: &str, auth: &AtlassianAuth) -> Result<Self> {
        let valid = !space_key.is_empty()
            && space_key.len() <= 255
            && space_key.chars().all(|c| c.is_alphanumeric() || matches!(c, '~' | '_' | '-'));
        if !valid {
            return Err(Error::InvalidInput("the Confluence space key is not valid".into()));
        }
        let base_url = config.base_url.trim_end_matches('/').to_owned();
        Ok(Self {
            http: auth.client(PROVIDER, config)?,
            base_url,
            space_key: space_key.to_owned(),
            page_size: 25,
            expand: "body.storage,version".to_owned(),
            concurrency: DEFAULT_CONCURRENCY,
            max_documents: DEFAULT_MAX_DOCUMENTS,
            limits: Limits::default(),
        })
    }

    /// Lists `size` pages per request (1 to 250, 25 by default).
    #[must_use]
    pub fn with_page_size(mut self, size: usize) -> Self {
        self.page_size = size.clamp(1, MAX_PAGE_SIZE);
        self
    }

    /// Converts up to `concurrency` page bodies at once (4 by default, at
    /// most 64).
    #[must_use]
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = super::common::concurrency(concurrency);
        self
    }

    /// Returns at most `max` documents (10 000 by default).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    /// Limits of the HTML conversion (size and nesting of a page body).
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    async fn list(&self, start: usize) -> Result<(Vec<Page>, Option<String>)> {
        let (limit, offset) = (self.page_size.to_string(), start.to_string());
        let query = query_string(&[
            ("spaceKey", &self.space_key),
            ("type", "page"),
            ("expand", &self.expand),
            ("limit", &limit),
            ("start", &offset),
        ]);
        let listing: Listing = self.http.get_json(&format!("/rest/api/content?{query}")).await?;
        let next = (listing.links.next.is_some() && !listing.results.is_empty())
            .then(|| (start + listing.results.len()).to_string());
        Ok((listing.results, next))
    }

    async fn document(&self, page: Page) -> Result<Document> {
        let html = page.body.and_then(|b| b.storage).and_then(|s| s.value).unwrap_or_default();
        if html.len() as u64 > self.limits.max_bytes {
            return Err(Error::LimitExceeded(format!(
                "the Confluence page {} is larger than {} bytes",
                page.id, self.limits.max_bytes
            )));
        }
        let text = html_to_text(html, self.limits).await?;
        let title = page.title.unwrap_or_default();
        let content = if text.is_empty() { title.clone() } else { format!("{title}\n\n{text}") };
        let url = format!(
            "{}/spaces/{}/pages/{}",
            self.base_url,
            percent_encode(&self.space_key, false),
            percent_encode(&page.id, false)
        );
        let mut document = Document::new(content)
            .with_metadata("id", page.id.clone())
            .with_metadata("title", title)
            .with_metadata("url", url)
            .with_metadata("space", self.space_key.clone());
        for (name, value) in [("status", page.status), ("type", page.kind)] {
            if let Some(value) = value {
                document = document.with_metadata(name, value);
            }
        }
        if let Some(version) = page.version {
            if let Some(number) = version.number {
                document = document.with_metadata("version", number);
            }
            if let Some(when) = version.when {
                document = document.with_metadata("updated_at", when);
            }
            if let Some(name) = version.by.and_then(|by| by.display_name) {
                document = document.with_metadata("updated_by", name);
            }
        }
        Ok(document.with_id(page.id))
    }
}

#[async_trait]
impl BaseLoader for ConfluencePagesLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let pages = paginate(move |token| async move {
            let start = match token {
                Some(token) => token.parse().map_err(|_| Error::Parse("bad page offset".into()))?,
                None => 0,
            };
            self.list(start).await
        })
        .take(self.max_documents);
        let documents = pages
            .map(move |page| async move {
                match page {
                    Ok(page) => self.document(page).await,
                    Err(error) => Err(error),
                }
            })
            .buffered(self.concurrency);
        finish(documents, self.max_documents)
    }
}
