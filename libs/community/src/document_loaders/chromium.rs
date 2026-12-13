//! The raw HTML of web pages rendered by headless Chromium,
//! `AsyncChromiumLoader` of LangChain's `langchain_community`.

use std::path::PathBuf;
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Result};

use super::browser::{Browser, BrowserError, ContextOptions, LaunchOptions, get_user_agent};

/// Playwright's default navigation timeout.
const GOTO_TIMEOUT: Duration = Duration::from_secs(30);

/// Loads the HTML of web pages after Chromium has run their JavaScript:
/// Python's `AsyncChromiumLoader`.
///
/// Each URL gets its own browser (headless by default) and a page with the
/// user agent: the one given, else `USER_AGENT`, else
/// `DefaultLangchainUserAgent` (with a warning, when the loader is made).
/// The page is loaded until `load` (at most 30 seconds) and its document is
/// `page.content()`, with metadata `{"source": url}`. As in Python, a page
/// that fails to load gives the document `Error: <Playwright's message>`;
/// only a browser that cannot be launched fails the load.
///
/// [`load`](BaseLoader::load) and [`lazy_load`](BaseLoader::lazy_load)
/// scrape the URLs at the same time, as Python's `aload`, at most
/// [`with_concurrency`](Self::with_concurrency) (8) at once, and keep their
/// order. The browser is found as for
/// [`PlaywrightUrlLoader`](super::PlaywrightUrlLoader).
#[derive(Debug, Clone)]
pub struct AsyncChromiumLoader {
    urls: Vec<String>,
    headless: bool,
    user_agent: String,
    executable: Option<PathBuf>,
    concurrency: usize,
}

impl AsyncChromiumLoader {
    /// A loader of `urls`, headless, with the default user agent.
    pub fn new<S: Into<String>>(urls: impl IntoIterator<Item = S>) -> Self {
        Self {
            urls: urls.into_iter().map(Into::into).collect(),
            headless: true,
            user_agent: get_user_agent(),
            executable: None,
            concurrency: 8,
        }
    }

    /// Whether the browser runs without a window (`headless`).
    #[must_use]
    pub fn with_headless(mut self, headless: bool) -> Self {
        self.headless = headless;
        self
    }

    /// The user agent of the pages (`user_agent`).
    #[must_use]
    pub fn with_user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = user_agent.into();
        self
    }

    /// The Chromium to launch, instead of Playwright's or an installed one.
    #[must_use]
    pub fn with_executable_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.executable = Some(path.into());
        self
    }

    /// How many URLs are scraped at once (at least 1).
    #[must_use]
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency.max(1);
        self
    }

    /// `ascrape_playwright(url)`: the page's HTML, or `Error: ...`.
    pub async fn ascrape_playwright(&self, url: &str) -> Result<String> {
        tracing::info!("Starting scraping...");
        let options = LaunchOptions {
            executable: self.executable.clone(),
            headless: self.headless,
            proxy: None,
            args: Vec::new(),
        };
        let browser = Browser::launch(&options).await?;
        let result = self.scrape(&browser, url).await;
        browser.close().await;
        Ok(match result {
            Ok(html) => {
                tracing::info!("Content scraped");
                html
            }
            Err(error) => format!("Error: {error}"),
        })
    }

    async fn scrape(
        &self,
        browser: &Browser,
        url: &str,
    ) -> std::result::Result<String, BrowserError> {
        // `browser.new_page(user_agent=...)` makes a context of its own.
        let options = ContextOptions {
            user_agent: Some(self.user_agent.clone()),
            ..ContextOptions::default()
        };
        let context =
            browser.new_context(options).await.map_err(|e| e.of_call("Browser.new_page", &[]))?;
        let page = context.new_page().await.map_err(|e| e.of_call("Browser.new_page", &[]))?;
        page.goto(url, "load", Some(GOTO_TIMEOUT)).await?;
        page.content_text().await
    }
}

#[async_trait]
impl BaseLoader for AsyncChromiumLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let mut documents = Vec::new();
        let mut stream = self.lazy_load();
        while let Some(document) = stream.next().await {
            documents.push(document?);
        }
        Ok(documents)
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        stream::iter(self.urls.iter())
            .map(move |url| async move {
                let html = self.ascrape_playwright(url).await?;
                Ok(Document::new(html).with_metadata("source", url.as_str()))
            })
            .buffered(self.concurrency)
            .boxed()
    }
}
