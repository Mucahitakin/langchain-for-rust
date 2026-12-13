//! Web pages rendered by Browserless, `BrowserlessLoader` of LangChain's
//! `langchain_community`.

use std::fmt;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use serde_json::{Value, json};

const BASE_URL: &str = "https://chrome.browserless.io";

/// Loads web pages through [Browserless](https://browserless.io): Python's
/// `BrowserlessLoader`.
///
/// With `text_content` (the default) each URL is sent to `/scrape` and the
/// document is the text of its `body`; without it, to `/content`, and the
/// document is the page's HTML, whatever the reply's status, as Python
/// does. The metadata is `{"source": url}`. Requests are not retried, as
/// with `requests` in Python, and any failure ends the load.
#[derive(Clone)]
pub struct BrowserlessLoader {
    client: reqwest::Client,
    base_url: String,
    api_token: SecretString,
    urls: Vec<String>,
    text_content: bool,
}

impl fmt::Debug for BrowserlessLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BrowserlessLoader")
            .field("urls", &self.urls)
            .field("text_content", &self.text_content)
            .finish_non_exhaustive()
    }
}

impl BrowserlessLoader {
    /// A loader of `urls` with the API token `api_token`.
    pub fn new<S: Into<String>>(
        api_token: &SecretString,
        urls: impl IntoIterator<Item = S>,
    ) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: BASE_URL.to_owned(),
            api_token: api_token.clone(),
            urls: urls.into_iter().map(Into::into).collect(),
            text_content: true,
        }
    }

    /// Loads the text of `body` (`true`, the default) or the HTML.
    #[must_use]
    pub fn with_text_content(mut self, text_content: bool) -> Self {
        self.text_content = text_content;
        self
    }

    /// Another Browserless endpoint, such as a self-hosted one.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_owned();
        self
    }

    fn failed(&self, error: &reqwest::Error) -> Error {
        // The token travels in the query string: keep the URL out.
        let message = error.to_string().replace(self.api_token.expose(), "[REDACTED]");
        Error::Transport { message, retryable: false }
    }

    async fn load_url(&self, url: &str) -> Result<Document> {
        let (path, body) = if self.text_content {
            ("scrape", json!({"url": url, "elements": [{"selector": "body"}]}))
        } else {
            ("content", json!({"url": url}))
        };
        let endpoint = url::Url::parse_with_params(
            &format!("{}/{path}", self.base_url),
            [("token", self.api_token.expose())],
        )
        .map_err(|e| Error::Config(format!("the Browserless URL is not valid: {e}")))?;
        let response = self
            .client
            .post(endpoint)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .send()
            .await
            .map_err(|e| self.failed(&e.without_url()))?;
        let text = response.text().await.map_err(|e| self.failed(&e.without_url()))?;
        let content = if self.text_content {
            let reply: Value = serde_json::from_str(&text)
                .map_err(|e| Error::Parse(format!("the Browserless reply is not JSON: {e}")))?;
            match reply["data"][0]["results"][0]["text"].as_str() {
                Some(text) => text.to_owned(),
                None => {
                    return Err(Error::Parse(
                        "the Browserless reply has no data[0].results[0].text".into(),
                    ));
                }
            }
        } else {
            text
        };
        Ok(Document::new(content).with_metadata("source", url))
    }
}

#[async_trait]
impl BaseLoader for BrowserlessLoader {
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
