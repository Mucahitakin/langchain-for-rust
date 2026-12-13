//! Web pages rendered by Chromium and parsed like Unstructured does,
//! `PlaywrightURLLoader` of LangChain's `langchain_community`.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Error, Result};
use tokio::sync::mpsc;

use super::browser::{
    Browser, BrowserContext, BrowserError, ContextOptions, LaunchOptions, Page, read_storage_state,
};
pub use super::browser::{BrowserProxy, PageResponse};
use super::unstructured_html::{HtmlOptions, partition_html};

/// Turns a rendered page into the text of its document, Python's
/// `PlaywrightEvaluator`.
#[async_trait]
pub trait PlaywrightEvaluator: Send + Sync {
    /// The text of `page`, which `response` loaded in `browser`.
    async fn evaluate(
        &self,
        page: &Page,
        browser: &Browser,
        response: &PageResponse,
    ) -> Result<String>;
}

/// The default evaluator, Python's `UnstructuredHtmlEvaluator`: removes the
/// visible elements of each selector, then gives the text of the elements
/// `partition_html` finds in the page's HTML, joined by blank lines.
///
/// Selectors are those of Playwright's `css` (the default; it also matches
/// inside open shadow roots) and `xpath` engines (`xpath=…`, or a selector
/// starting with `//` or `..`), and `id=`, `data-testid=`, `data-test-id=`
/// and `data-test=`. Other Playwright selectors (`text=`, `>>` chains,
/// pseudo-classes such as `:has-text()`) fail. As in Python, all matches are
/// counted first and each is then looked up again by its position, so after
/// a removal some later matches are skipped.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnstructuredHtmlEvaluator {
    remove_selectors: Vec<String>,
}

impl UnstructuredHtmlEvaluator {
    /// An evaluator that first removes what `remove_selectors` match.
    pub fn new<S: Into<String>>(remove_selectors: impl IntoIterator<Item = S>) -> Self {
        Self { remove_selectors: remove_selectors.into_iter().map(Into::into).collect() }
    }

    async fn text(&self, page: &Page) -> std::result::Result<String, Failure> {
        for selector in &self.remove_selectors {
            page.remove_visible(selector).await?;
        }
        let html = page.content_text().await?;
        let elements = partition_html(&html, HtmlOptions::default())?;
        Ok(elements.iter().map(|e| e.text.as_str()).collect::<Vec<_>>().join("\n\n"))
    }
}

#[async_trait]
impl PlaywrightEvaluator for UnstructuredHtmlEvaluator {
    async fn evaluate(&self, page: &Page, _: &Browser, _: &PageResponse) -> Result<String> {
        self.text(page).await.map_err(Failure::into_error)
    }
}

/// An error of a page, with the text Python logs for it.
pub(crate) enum Failure {
    Browser(BrowserError),
    Other(Error),
}

impl Failure {
    pub(crate) fn into_error(self) -> Error {
        match self {
            Self::Browser(error) => error.into(),
            Self::Other(error) => error,
        }
    }
}

impl From<BrowserError> for Failure {
    fn from(error: BrowserError) -> Self {
        Self::Browser(error)
    }
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        Self::Other(error)
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Browser(error) => fmt::Display::fmt(error, f),
            Self::Other(Error::Transport { message, .. } | Error::Value(message)) => {
                f.write_str(message)
            }
            Self::Other(error) => fmt::Display::fmt(error, f),
        }
    }
}

/// Loads web pages with Chromium, which runs their JavaScript, and parses
/// their HTML as Unstructured does: Python's `PlaywrightURLLoader`.
///
/// One browser is launched for all URLs (headless by default), with one
/// context, optionally restored from a Playwright `storage_state` file
/// (`with_browser_session`; a missing file is logged and ignored). Each URL
/// gets its own page, loaded with `page.goto(url, timeout=..., wait_until=...)`
/// then `page.wait_for_load_state(wait_until)`; the page's text comes from
/// the evaluator ([`UnstructuredHtmlEvaluator`] by default) and its metadata
/// is `{"source": url}`. A URL that fails is logged and skipped
/// (`continue_on_failure`, on by default), else it ends the load.
///
/// Pages are 1280x720, like Playwright's default viewport. The browser is
/// the Chromium Playwright installed (`playwright install chromium`, in
/// `PLAYWRIGHT_BROWSERS_PATH` or Playwright's cache; its headless shell when
/// headless), else an installed Chrome, Chromium or Edge, or the one given
/// to [`with_executable_path`](Self::with_executable_path). It starts with
/// Playwright's switches and a fresh profile, which is removed afterwards.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::PlaywrightUrlLoader;
/// use langchain_core::BaseLoader;
///
/// let loader = PlaywrightUrlLoader::new(["https://example.com"])
///     .with_remove_selectors(["header", "footer"])?
///     .with_wait_until(Some("domcontentloaded"));
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct PlaywrightUrlLoader {
    urls: Vec<String>,
    continue_on_failure: bool,
    headless: bool,
    proxy: Option<BrowserProxy>,
    browser_session: Option<PathBuf>,
    timeout_ms: Option<u64>,
    wait_until: Option<String>,
    evaluator: Arc<dyn PlaywrightEvaluator>,
    custom_evaluator: bool,
    has_remove_selectors: bool,
    executable: Option<PathBuf>,
}

impl fmt::Debug for PlaywrightUrlLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlaywrightUrlLoader")
            .field("urls", &self.urls)
            .field("continue_on_failure", &self.continue_on_failure)
            .field("headless", &self.headless)
            .field("browser_session", &self.browser_session)
            .field("timeout_ms", &self.timeout_ms)
            .field("wait_until", &self.wait_until)
            .finish_non_exhaustive()
    }
}

impl PlaywrightUrlLoader {
    /// A loader of `urls` with Python's defaults: headless, continuing on
    /// failure, a 30-second timeout, waiting until `load`.
    pub fn new<S: Into<String>>(urls: impl IntoIterator<Item = S>) -> Self {
        Self {
            urls: urls.into_iter().map(Into::into).collect(),
            continue_on_failure: true,
            headless: true,
            proxy: None,
            browser_session: None,
            timeout_ms: Some(30_000),
            wait_until: Some("load".into()),
            evaluator: Arc::new(UnstructuredHtmlEvaluator::default()),
            custom_evaluator: false,
            has_remove_selectors: false,
            executable: None,
        }
    }

    /// Whether a URL that fails is logged and skipped (`continue_on_failure`).
    #[must_use]
    pub fn with_continue_on_failure(mut self, continue_on_failure: bool) -> Self {
        self.continue_on_failure = continue_on_failure;
        self
    }

    /// Whether the browser runs without a window (`headless`).
    #[must_use]
    pub fn with_headless(mut self, headless: bool) -> Self {
        self.headless = headless;
        self
    }

    /// Removes the visible elements these selectors match before parsing
    /// (`remove_selectors`; see [`UnstructuredHtmlEvaluator`]). Fails, as
    /// in Python, with a custom evaluator.
    pub fn with_remove_selectors<S: Into<String>>(
        mut self,
        selectors: impl IntoIterator<Item = S>,
    ) -> Result<Self> {
        let selectors: Vec<String> = selectors.into_iter().map(Into::into).collect();
        if !selectors.is_empty() && self.custom_evaluator {
            return Err(both_error());
        }
        self.has_remove_selectors = !selectors.is_empty();
        if !self.custom_evaluator {
            self.evaluator = Arc::new(UnstructuredHtmlEvaluator::new(selectors));
        }
        Ok(self)
    }

    /// Turns pages into text with `evaluator` (`evaluator`). Fails, as in
    /// Python, with `remove_selectors`.
    pub fn with_evaluator(mut self, evaluator: Arc<dyn PlaywrightEvaluator>) -> Result<Self> {
        if self.has_remove_selectors {
            return Err(both_error());
        }
        self.evaluator = evaluator;
        self.custom_evaluator = true;
        Ok(self)
    }

    /// Sends the browser's requests through a proxy (`proxy`).
    #[must_use]
    pub fn with_proxy(mut self, proxy: BrowserProxy) -> Self {
        self.proxy = Some(proxy);
        self
    }

    /// Restores cookies and `localStorage` from a Playwright
    /// `storage_state` file (`browser_session`).
    #[must_use]
    pub fn with_browser_session(mut self, path: impl Into<PathBuf>) -> Self {
        self.browser_session = Some(path.into());
        self
    }

    /// The navigation timeout in milliseconds (`timeout`): `None` is
    /// Playwright's default of 30 seconds, `Some(0)` none.
    #[must_use]
    pub fn with_timeout(mut self, timeout_ms: Option<u64>) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// When navigation has succeeded (`wait_until`): `load` (`None`),
    /// `domcontentloaded`, `networkidle` or `commit`. Another value fails
    /// each URL, as in Python.
    #[must_use]
    pub fn with_wait_until(mut self, wait_until: Option<&str>) -> Self {
        self.wait_until = wait_until.map(str::to_owned);
        self
    }

    /// The Chromium to launch, instead of Playwright's or an installed one.
    #[must_use]
    pub fn with_executable_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.executable = Some(path.into());
        self
    }

    fn timeout(&self) -> Option<Duration> {
        match self.timeout_ms {
            None => Some(Duration::from_secs(30)),
            Some(0) => None,
            Some(ms) => Some(Duration::from_millis(ms)),
        }
    }

    async fn load_page(
        &self,
        context: &BrowserContext,
        browser: &Browser,
        url: &str,
    ) -> std::result::Result<Document, Failure> {
        let wait_until = self.wait_until.as_deref().unwrap_or("load");
        let page = context.new_page().await?;
        let Some(response) = page.goto(url, wait_until, self.timeout()).await? else {
            return Err(Error::Value(format!("page.goto() returned None for url {url}")).into());
        };
        page.wait_for_load_state(wait_until, self.timeout()).await?;
        let text = self.evaluator.evaluate(&page, browser, &response).await?;
        page.close().await;
        Ok(Document::new(text).with_metadata("source", url))
    }

    /// Sends each document, in order, until the receiver is dropped.
    async fn run(&self, sender: mpsc::Sender<Result<Document>>) {
        let options = LaunchOptions {
            executable: self.executable.clone(),
            headless: self.headless,
            proxy: self.proxy.clone(),
            args: Vec::new(),
        };
        let browser = match Browser::launch(&options).await {
            Ok(browser) => browser,
            Err(error) => {
                let _ = sender.send(Err(error.into())).await;
                return;
            }
        };
        let mut context_options = ContextOptions {
            credentials: self.proxy.as_ref().and_then(BrowserProxy::credentials),
            ..ContextOptions::default()
        };
        if let Some(path) = &self.browser_session {
            if path.exists() {
                match read_storage_state(path).await {
                    Ok(state) => context_options.storage_state = Some(state),
                    Err(error) => {
                        browser.close().await;
                        let _ = sender.send(Err(error.into())).await;
                        return;
                    }
                }
            } else {
                tracing::warn!("Session file not found: {}", path.display());
            }
        }
        let context = match browser
            .new_context(context_options)
            .await
            .map_err(|e| e.of_call("Browser.new_context", &[]))
        {
            Ok(context) => context,
            Err(error) => {
                browser.close().await;
                let _ = sender.send(Err(error.into())).await;
                return;
            }
        };
        for url in &self.urls {
            match self.load_page(&context, &browser, url).await {
                Ok(document) => {
                    if sender.send(Ok(document)).await.is_err() {
                        break;
                    }
                }
                Err(error) if self.continue_on_failure => {
                    tracing::error!("Error fetching or processing {url}, exception: {error}");
                }
                Err(error) => {
                    let _ = sender.send(Err(error.into_error())).await;
                    break;
                }
            }
        }
        context.close().await;
        browser.close().await;
    }
}

fn both_error() -> Error {
    Error::Value("`remove_selectors` and `evaluator` cannot be both not None".into())
}

#[async_trait]
impl BaseLoader for PlaywrightUrlLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let mut documents = Vec::new();
        let mut failure = None;
        let mut stream = self.lazy_load();
        // Read to the end, so the browser is closed before returning.
        while let Some(document) = stream.next().await {
            match document {
                Ok(document) if failure.is_none() => documents.push(document),
                Ok(_) => {}
                Err(error) => failure = failure.or(Some(error)),
            }
        }
        failure.map_or(Ok(documents), Err)
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let (sender, receiver) = mpsc::channel(1);
        let this = self.clone();
        tokio::spawn(async move { this.run(sender).await });
        stream::unfold(receiver, |mut receiver| async move {
            receiver.recv().await.map(|item| (item, receiver))
        })
        .boxed()
    }
}
