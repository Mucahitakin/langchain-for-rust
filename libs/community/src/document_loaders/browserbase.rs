//! Web pages rendered by a browser hosted on Browserbase,
//! `BrowserbaseLoader` of LangChain's `langchain_community`.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::json;

use super::browser::{Browser, Tls};

const PROVIDER: &str = "browserbase";
const BASE_URL: &str = "https://api.browserbase.com";
const KEY_VARIABLE: &str = "BROWSERBASE_API_KEY";
/// Playwright's default navigation timeout.
const GOTO_TIMEOUT: Duration = Duration::from_secs(30);

/// A session of the Browserbase API.
#[derive(Deserialize)]
struct Session {
    #[serde(rename = "connectUrl")]
    connect_url: Option<String>,
}

/// Loads web pages with a browser hosted on
/// [Browserbase](https://browserbase.com): Python's `BrowserbaseLoader`.
///
/// For each URL, a session is created in the project (or the session given
/// with [`with_session_id`](Self::with_session_id) is used), its browser is
/// connected to over the Chrome DevTools Protocol, and the first page of
/// its first context loads the URL (until `load`, at most 30 seconds). The
/// document is the page's HTML, or the `innerText` of `body` with
/// [`with_text_content`](Self::with_text_content); its metadata is
/// `{"url": url}`. Any failure ends the load.
///
/// The key comes from [`with_api_key`](Self::with_api_key) or
/// `BROWSERBASE_API_KEY`; `BROWSERBASE_BASE_URL` and
/// `BROWSERBASE_CUSTOM_HEADERS` (`Name: value` lines) apply as in the
/// Browserbase SDK. As in Python, setting [`with_proxy`](Self::with_proxy)
/// fails the load: the loader passes `proxy`, which the SDK's
/// `sessions.create` does not take.
#[derive(Clone)]
pub struct BrowserbaseLoader {
    http: HttpClient,
    urls: Vec<String>,
    text_content: bool,
    project_id: Option<String>,
    session_id: Option<String>,
    proxy: Option<bool>,
}

impl fmt::Debug for BrowserbaseLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BrowserbaseLoader")
            .field("urls", &self.urls)
            .field("text_content", &self.text_content)
            .field("project_id", &self.project_id)
            .field("session_id", &self.session_id)
            .field("proxy", &self.proxy)
            .finish_non_exhaustive()
    }
}

impl BrowserbaseLoader {
    /// A loader of `urls` with the key from `BROWSERBASE_API_KEY`.
    pub fn new<S: Into<String>>(urls: impl IntoIterator<Item = S>) -> Result<Self> {
        let key = std::env::var(KEY_VARIABLE).map_err(|_| {
            Error::Config(
                "The api_key client option must be set either by passing api_key to the client \
                 or by setting the BROWSERBASE_API_KEY environment variable"
                    .into(),
            )
        })?;
        Self::with_api_key(urls, &SecretString::new(key))
    }

    /// A loader of `urls` with the key `api_key`.
    pub fn with_api_key<S: Into<String>>(
        urls: impl IntoIterator<Item = S>,
        api_key: &SecretString,
    ) -> Result<Self> {
        let base_url = std::env::var("BROWSERBASE_BASE_URL")
            .ok()
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| BASE_URL.to_owned());
        let mut config = HttpConfig::new(base_url);
        config.timeout = Duration::from_secs(60);
        config.retry.max_retries = 2;
        Self::with_config(urls, api_key, config)
    }

    /// A loader of `urls` reaching Browserbase with `config`.
    pub fn with_config<S: Into<String>>(
        urls: impl IntoIterator<Item = S>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let mut http =
            HttpClient::new(PROVIDER, config)?.with_secret("x-bb-api-key", "", api_key)?;
        if let Ok(headers) = std::env::var("BROWSERBASE_CUSTOM_HEADERS") {
            for line in headers.split('\n') {
                if let Some((name, value)) = line.split_once(':') {
                    http = http.with_named_header(name.trim(), value.trim())?;
                }
            }
        }
        Ok(Self {
            http,
            urls: urls.into_iter().map(Into::into).collect(),
            text_content: false,
            project_id: None,
            session_id: None,
            proxy: None,
        })
    }

    /// Loads the text of `body` instead of the HTML (`text_content`).
    #[must_use]
    pub fn with_text_content(mut self, text_content: bool) -> Self {
        self.text_content = text_content;
        self
    }

    /// The project new sessions are created in (`project_id`).
    #[must_use]
    pub fn with_project_id(mut self, project_id: impl Into<String>) -> Self {
        self.project_id = Some(project_id.into());
        self
    }

    /// Uses this existing session for every URL (`session_id`).
    #[must_use]
    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    /// `proxy`; see the type's documentation.
    #[must_use]
    pub fn with_proxy(mut self, proxy: bool) -> Self {
        self.proxy = Some(proxy);
        self
    }

    async fn connect_url(&self) -> Result<String> {
        let session: Session = if let Some(id) = &self.session_id {
            if id.is_empty() || id.contains(['/', '?', '#']) {
                return Err(Error::InvalidInput(format!("invalid session id {id:?}")));
            }
            self.http.get_json(&format!("/v1/sessions/{id}")).await?
        } else {
            let Some(project_id) = &self.project_id else {
                return Err(Error::Value("project_id is required to create a session".into()));
            };
            if self.proxy.is_some() {
                return Err(Error::Value(
                    "Sessions.create() got an unexpected keyword argument 'proxy'".into(),
                ));
            }
            self.http.post_json("/v1/sessions", &json!({"projectId": project_id})).await?
        };
        session.connect_url.ok_or_else(|| {
            Error::Value("BrowserType.connect_over_cdp: endpoint_url is required".into())
        })
    }

    async fn load_url(&self, url: &str) -> Result<Document> {
        let connect_url = self.connect_url().await?;
        let tls = Tls::system()?;
        let browser = Browser::connect_over_cdp(&connect_url, Some(&tls))
            .await
            .map_err(|e| e.of_call("BrowserType.connect_over_cdp", &[]))?;
        let result = async {
            let page = browser.first_page().await?;
            page.goto(url, "load", Some(GOTO_TIMEOUT)).await?;
            let content = if self.text_content {
                page.inner_text_of("body").await?
            } else {
                page.content_text().await?
            };
            page.close().await;
            Ok::<_, super::browser::BrowserError>(content)
        }
        .await;
        browser.close().await;
        Ok(Document::new(result?).with_metadata("url", url))
    }
}

#[async_trait]
impl BaseLoader for BrowserbaseLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let mut documents = Vec::new();
        for url in &self.urls {
            documents.push(self.load_url(url).await?);
        }
        Ok(documents)
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        stream::iter(self.urls.iter())
            .then(move |url| self.load_url(url))
            .scan(false, |failed, item| {
                let done = *failed;
                *failed = item.is_err();
                async move { (!done).then_some(item) }
            })
            .boxed()
    }
}
