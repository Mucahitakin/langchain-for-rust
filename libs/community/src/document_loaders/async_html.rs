//! `AsyncHtmlLoader` of `langchain_community.document_loaders.async_html`:
//! the raw HTML of each URL, fetched concurrently, with the title,
//! description and language BeautifulSoup finds in it.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, FuturesOrdered, FuturesUnordered, StreamExt};
use langchain_core::{BaseLoader, Document, Error, Result};
use langchain_soup::{ROOT, Soup};
use serde_json::{Map, Value};
use tokio::sync::Semaphore;

/// `get_user_agent()` as `async_html` reads it once, when Python imports the
/// module: `USER_AGENT`, else `DefaultLangchainUserAgent` with a warning.
fn default_user_agent() -> &'static str {
    static AGENT: OnceLock<String> = OnceLock::new();
    AGENT.get_or_init(|| match std::env::var("USER_AGENT") {
        Ok(agent) if !agent.is_empty() => agent,
        _ => {
            tracing::warn!(
                "USER_AGENT environment variable not set, consider setting it to identify your \
                 requests."
            );
            "DefaultLangchainUserAgent".to_owned()
        }
    })
}

/// `default_header_template`, in its order.
fn default_header_template() -> Vec<(String, String)> {
    [
        ("User-Agent", default_user_agent()),
        ("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8"),
        ("Accept-Language", "en-US,en;q=0.5"),
        ("Referer", "https://www.google.com/"),
        ("DNT", "1"),
        ("Connection", "keep-alive"),
        ("Upgrade-Insecure-Requests", "1"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect()
}

/// The parsers `_check_parser` accepts.
const VALID_PARSERS: &[&str] = &["html.parser", "lxml", "xml", "lxml-xml", "html5lib"];

/// Loads the HTML of web pages as they are, one document per URL, like
/// Python's `AsyncHtmlLoader`.
///
/// Every URL is requested at once, at most `requests_per_second` (2) at a
/// time. `load` and `lazy_load` fetch every page, then give the documents
/// in the order of the URLs, as Python's `load` does;
/// [`alazy_load`](Self::alazy_load) gives each as it is ready, honouring
/// [`with_preserve_order`](Self::with_preserve_order). Each request
/// sends Python's header template (a browser-like `Accept`, `Referer:
/// https://www.google.com/`, and `USER_AGENT` or `DefaultLangchainUserAgent`
/// as the user agent) and is tried three times when the connection fails or
/// times out, waiting 2 and then 3 seconds. Pages are read whatever their
/// status, decoded with the charset of their `Content-Type` (UTF-8 by
/// default); a page that does not decode becomes an empty document, as in
/// Python.
///
/// Metadata: `source`, and the `title`, the `description` of `<meta
/// name="description">` and the `lang` of `<html>` when the page has those
/// elements, read with Beautiful Soup's `html.parser` tree (see
/// `langchain-soup`); URLs ending in `.xml` are read as XML. The page text
/// is not cleaned: pass the documents to a transformer such as
/// `BeautifulSoupTransformer` for that.
///
/// As in Python, nothing stops these requests from reaching private
/// networks, proxies from the environment are used only with
/// [`with_trust_env`](Self::with_trust_env), and the HTTP client is not
/// aiohttp: without a `User-Agent` in a header template given with
/// [`with_header_template`](Self::with_header_template), none is sent
/// (aiohttp would send its own).
#[derive(Debug, Clone)]
pub struct AsyncHtmlLoader {
    web_paths: Vec<String>,
    headers: Vec<(String, String)>,
    verify_ssl: bool,
    default_parser: String,
    requests_per_second: usize,
    ignore_load_errors: bool,
    preserve_order: bool,
    trust_env: bool,
    timeout: Duration,
    retry_delays: Vec<Duration>,
}

impl AsyncHtmlLoader {
    /// Loads `web_paths` (`web_path` in Python, a URL or a list of them).
    pub fn new<I, S>(web_paths: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            web_paths: web_paths.into_iter().map(Into::into).collect(),
            headers: default_header_template(),
            verify_ssl: true,
            default_parser: "html.parser".to_owned(),
            requests_per_second: 2,
            ignore_load_errors: false,
            preserve_order: true,
            trust_env: false,
            // aiohttp's default `ClientTimeout(total=300)`.
            timeout: Duration::from_secs(300),
            // `cooldown * backoff ** i` with cooldown 2 and backoff 1.5.
            retry_delays: vec![Duration::from_secs(2), Duration::from_secs(3)],
        }
    }

    /// `header_template`: the headers sent instead of the default template.
    /// Python adds a random `User-Agent` from `fake_useragent` when the
    /// template has none and that package is installed; here, as in Python
    /// without it, none is added.
    #[must_use]
    pub fn with_header_template<I, K, V>(mut self, headers: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let headers: Vec<(String, String)> =
            headers.into_iter().map(|(k, v)| (k.into(), v.into())).collect();
        // `header_template or default_header_template`: an empty template
        // is falsy.
        self.headers = if headers.is_empty() { default_header_template() } else { headers };
        self
    }

    /// `verify_ssl`: `false` accepts any TLS certificate.
    #[must_use]
    pub fn with_verify_ssl(mut self, verify: bool) -> Self {
        self.verify_ssl = verify;
        self
    }

    /// `default_parser`: the BeautifulSoup parser of the pages whose URL does
    /// not end in `.xml`. Only `html.parser` (the default) is available here;
    /// `lxml` and `html5lib` fail when a page is read, and a name Python does
    /// not know fails with Python's message.
    #[must_use]
    pub fn with_default_parser(mut self, parser: impl Into<String>) -> Self {
        self.default_parser = parser.into();
        self
    }

    /// `requests_per_second`: how many requests run at once (2). Zero makes
    /// every request wait forever, as `asyncio.Semaphore(0)` does.
    #[must_use]
    pub fn with_requests_per_second(mut self, requests: usize) -> Self {
        self.requests_per_second = requests;
        self
    }

    /// `ignore_load_errors`: a page whose connection still fails after the
    /// last try becomes an empty document instead of an error.
    #[must_use]
    pub fn with_ignore_load_errors(mut self, ignore: bool) -> Self {
        self.ignore_load_errors = ignore;
        self
    }

    /// `preserve_order`: whether [`alazy_load`](Self::alazy_load) gives the
    /// documents in the order of the URLs (the default) or as the pages
    /// arrive. `load` keeps the order either way, as in Python.
    #[must_use]
    pub fn with_preserve_order(mut self, preserve: bool) -> Self {
        self.preserve_order = preserve;
        self
    }

    /// `trust_env`: use the proxies of the environment (`HTTP_PROXY`,
    /// `HTTPS_PROXY`, `NO_PROXY`).
    #[must_use]
    pub fn with_trust_env(mut self, trust: bool) -> Self {
        self.trust_env = trust;
        self
    }

    /// The deadline of each request (300 seconds, aiohttp's default).
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// The waits between the three tries (2 and 3 seconds). For tests.
    #[doc(hidden)]
    #[must_use]
    pub fn with_retry_delays(mut self, delays: Vec<Duration>) -> Self {
        self.retry_delays = delays;
        self
    }

    fn client(&self) -> Result<reqwest::Client> {
        let mut builder = reqwest::Client::builder()
            .timeout(self.timeout)
            .redirect(reqwest::redirect::Policy::limited(10));
        if !self.trust_env {
            builder = builder.no_proxy();
        }
        if !self.verify_ssl {
            builder = builder.tls_danger_accept_invalid_certs(true);
        }
        builder.build().map_err(|e| Error::Config(format!("could not build the HTTP client: {e}")))
    }

    /// `_fetch`: the text of the page, tried three times.
    async fn fetch(&self, client: &reqwest::Client, url: &str) -> Result<String> {
        let tries = self.retry_delays.len() + 1;
        for i in 0..tries {
            match self.fetch_once(client, url).await {
                Ok(text) => return Ok(text),
                Err(Fetch::Fatal(error)) => return Err(error),
                Err(Fetch::Connection(message)) => {
                    if i == tries - 1 {
                        if self.ignore_load_errors {
                            tracing::warn!("Error fetching {url} after {tries} retries.");
                            return Ok(String::new());
                        }
                        return Err(transport(message));
                    }
                    tracing::warn!(
                        "Error fetching {url} with attempt {}/{tries}: {message}. Retrying...",
                        i + 1
                    );
                    tokio::time::sleep(self.retry_delays[i]).await;
                }
            }
        }
        Err(Error::InvalidInput("retry count exceeded".into()))
    }

    async fn fetch_once(
        &self,
        client: &reqwest::Client,
        url: &str,
    ) -> std::result::Result<String, Fetch> {
        let parsed = reqwest::Url::parse(url)
            .map_err(|_| Fetch::Fatal(Error::InvalidInput(url.to_owned())))?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(Fetch::Fatal(Error::InvalidInput(url.to_owned())));
        }
        let mut request = client.get(parsed);
        for (name, value) in &self.headers {
            request = request.header(name, value);
        }
        let response = request.send().await.map_err(|e| {
            if e.is_connect() || e.is_timeout() || e.is_request() {
                Fetch::Connection(connection_message(url, &e, self.verify_ssl))
            } else {
                Fetch::Fatal(transport(e.to_string()))
            }
        })?;
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let body = response.bytes().await.map_err(|e| {
            if e.is_timeout() {
                // `str(TimeoutError())`.
                Fetch::Connection(String::new())
            } else {
                Fetch::Fatal(transport(format!("Response payload is not completed: {e}")))
            }
        })?;
        Ok(match decode(&body, content_type.as_deref()) {
            Some(text) => text,
            None => {
                tracing::error!("Failed to decode content from {url}");
                String::new()
            }
        })
    }

    /// `fetch_all(urls)`: the text of every URL, in order.
    pub async fn fetch_all(&self, urls: &[String]) -> Result<Vec<String>> {
        let client = self.client()?;
        let semaphore = Arc::new(Semaphore::new(self.requests_per_second));
        let fetches: FuturesOrdered<_> =
            urls.iter().map(|url| self.fetch_limited(&client, &semaphore, url)).collect();
        fetches.map(|r| r.map(|(_, text)| text)).collect::<Vec<_>>().await.into_iter().collect()
    }

    async fn fetch_limited(
        &self,
        client: &reqwest::Client,
        semaphore: &Semaphore,
        url: &str,
    ) -> Result<(String, String)> {
        let _permit = semaphore.acquire().await.map_err(|e| transport(e.to_string()))?;
        Ok((url.to_owned(), self.fetch(client, url).await?))
    }

    /// `_to_document`.
    fn to_document(&self, url: &str, text: String) -> Result<Document> {
        let parser = if url.ends_with(".xml") { "xml" } else { self.default_parser.as_str() };
        if !VALID_PARSERS.contains(&parser) {
            return Err(Error::InvalidInput(format!(
                "`parser` must be one of {}.",
                VALID_PARSERS.join(", ")
            )));
        }
        let mut metadata = Map::new();
        metadata.insert("source".into(), Value::from(url));
        match parser {
            "html.parser" => build_metadata(&Soup::parse(&text), &mut metadata),
            "xml" | "lxml-xml" => xml_metadata(&text, &mut metadata),
            other => {
                return Err(Error::InvalidInput(format!(
                    "the `{other}` parser of BeautifulSoup is not available here; use html.parser"
                )));
            }
        }
        let mut document = Document::new(text);
        document.metadata = metadata;
        Ok(document)
    }
}

fn transport(message: String) -> Error {
    Error::Transport { message, retryable: false }
}

/// How a try failed.
enum Fetch {
    /// `aiohttp.ClientConnectionError` or a timeout: tried again.
    Connection(String),
    /// Anything else: raised at once.
    Fatal(Error),
}

/// aiohttp's `ClientConnectorError` text, with the error of this client in
/// place of the operating system's.
fn connection_message(url: &str, error: &reqwest::Error, verify_ssl: bool) -> String {
    if error.is_timeout() {
        return String::new();
    }
    let parsed = reqwest::Url::parse(url).ok();
    let host = parsed.as_ref().and_then(|u| u.host_str().map(str::to_owned)).unwrap_or_default();
    let port = parsed.as_ref().and_then(reqwest::Url::port_or_known_default).unwrap_or_default();
    let ssl = if verify_ssl { "default" } else { "False" };
    let mut source: &dyn std::error::Error = error;
    while let Some(inner) = source.source() {
        source = inner;
    }
    format!("Cannot connect to host {host}:{port} ssl:{ssl} [{source}]")
}

/// `ClientResponse.text()`: the body decoded with the `charset` of the
/// content type (when Python knows the codec), UTF-8 for JSON and
/// otherwise; `None` where Python raises `UnicodeDecodeError`.
fn decode(body: &[u8], content_type: Option<&str>) -> Option<String> {
    let content_type = content_type.unwrap_or_default().to_lowercase();
    let charset = content_type.split(';').skip(1).find_map(|part| {
        let (key, value) = part.split_once('=')?;
        (key.trim() == "charset").then(|| value.trim().trim_matches(['"', '\'']).to_owned())
    });
    let label = charset.as_deref().filter(|c| !c.is_empty()).unwrap_or("utf-8");
    let normalized = label.replace(['_', ' '], "-");
    match normalized.as_str() {
        "utf-8" | "utf8" | "u8" | "utf" | "cp65001" => String::from_utf8(body.to_vec()).ok(),
        "latin-1" | "latin1" | "iso-8859-1" | "iso8859-1" | "8859" | "cp819" | "l1"
        | "iso-ir-100" => Some(body.iter().map(|&b| char::from(b)).collect()),
        "ascii" | "us-ascii" | "646" => {
            body.is_ascii().then(|| String::from_utf8_lossy(body).into_owned())
        }
        _ => match encoding_rs::Encoding::for_label(normalized.as_bytes()) {
            Some(encoding) => encoding
                .decode_without_bom_handling_and_without_replacement(body)
                .map(|t| t.into_owned()),
            // An unknown codec: aiohttp falls back to UTF-8.
            None => String::from_utf8(body.to_vec()).ok(),
        },
    }
}

/// `_build_metadata(soup, url)` for an `html.parser` tree.
fn build_metadata(soup: &Soup, metadata: &mut Map<String, Value>) {
    if let Some(title) = soup.find(ROOT, "title") {
        metadata.insert("title".into(), Value::from(soup.get_text(title, "", false)));
    }
    if let Some(&description) =
        soup.find_all_with(ROOT, Some("meta"), "name", "description").first()
    {
        let content = soup
            .get(description, "content")
            .map_or_else(|| "No description found.".to_owned(), langchain_soup::AttrValue::as_text);
        metadata.insert("description".into(), Value::from(content));
    }
    if let Some(html) = soup.find(ROOT, "html") {
        let lang = soup
            .get(html, "lang")
            .map_or_else(|| "No language found.".to_owned(), langchain_soup::AttrValue::as_text);
        metadata.insert("language".into(), Value::from(lang));
    }
}

/// `_build_metadata` for a page read as XML (`BeautifulSoup(text, "xml")`):
/// elements are matched by their local name. Reading stops at the first
/// error, where lxml would try to recover.
fn xml_metadata(text: &str, metadata: &mut Map<String, Value>) {
    use quick_xml::events::Event;
    let mut reader = quick_xml::Reader::from_str(text.strip_prefix('\u{feff}').unwrap_or(text));
    let config = reader.config_mut();
    config.check_end_names = false;
    config.expand_empty_elements = true;
    let mut title: Option<String> = None;
    let mut title_depth: Option<usize> = None;
    let mut depth = 0usize;
    let mut description = None;
    let mut language = None;
    let attr = |e: &quick_xml::events::BytesStart<'_>, name: &str| -> Option<String> {
        let attribute = e.attributes().flatten().find(|a| a.key.as_ref() == name)?;
        let raw = attribute.value.into_owned();
        Some(quick_xml::escape::unescape(&raw).map(|v| v.into_owned()).unwrap_or(raw))
    };
    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                depth += 1;
                let local = e.local_name();
                match local.as_ref() {
                    "title" if title.is_none() => {
                        title = Some(String::new());
                        title_depth = Some(depth);
                    }
                    "meta"
                        if description.is_none()
                            && attr(&e, "name").as_deref() == Some("description") =>
                    {
                        description = Some(
                            attr(&e, "content").unwrap_or_else(|| "No description found.".into()),
                        );
                    }
                    "html" if language.is_none() => {
                        language =
                            Some(attr(&e, "lang").unwrap_or_else(|| "No language found.".into()));
                    }
                    _ => {}
                }
            }
            Ok(Event::End(_)) => {
                if title_depth == Some(depth) {
                    title_depth = None;
                }
                depth = depth.saturating_sub(1);
            }
            Ok(Event::Text(t)) => {
                if title_depth.is_some()
                    && let Some(title) = title.as_mut()
                {
                    title.push_str(&t.xml10_content());
                }
            }
            Ok(Event::GeneralRef(r)) => {
                if title_depth.is_some()
                    && let Some(title) = title.as_mut()
                {
                    match r.resolve_char_ref() {
                        Ok(Some(c)) => title.push(c),
                        Ok(None) => match quick_xml::escape::resolve_predefined_entity(&r) {
                            Some(text) => title.push_str(text),
                            // An entity this document would have to declare.
                            None => break,
                        },
                        Err(_) => break,
                    }
                }
            }
            Ok(Event::CData(t)) => {
                if title_depth.is_some()
                    && let Some(title) = title.as_mut()
                {
                    title.push_str(&t.xml10_content());
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            Ok(_) => {}
        }
    }
    if let Some(title) = title {
        metadata.insert("title".into(), Value::from(title));
    }
    if let Some(description) = description {
        metadata.insert("description".into(), Value::from(description));
    }
    if let Some(language) = language {
        metadata.insert("language".into(), Value::from(language));
    }
}

impl AsyncHtmlLoader {
    /// Python's `alazy_load`: documents in URL order, or as the pages
    /// arrive when `preserve_order` is off. A failing page ends the stream
    /// after the documents before it.
    pub fn alazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let client = match self.client() {
            Ok(client) => Arc::new(client),
            Err(error) => return stream::once(async move { Err(error) }).boxed(),
        };
        let semaphore = Arc::new(Semaphore::new(self.requests_per_second));
        let fetches = self.web_paths.iter().map(move |url| {
            let (client, semaphore) = (Arc::clone(&client), Arc::clone(&semaphore));
            async move { self.fetch_limited(&client, &semaphore, url).await }
        });
        let pages: BoxStream<'_, Result<(String, String)>> = if self.preserve_order {
            fetches.collect::<FuturesOrdered<_>>().boxed()
        } else {
            fetches.collect::<FuturesUnordered<_>>().boxed()
        };
        let mut failed = false;
        pages
            .map(move |page| page.and_then(|(url, text)| self.to_document(&url, text)))
            .take_while(move |result| {
                let go = !failed;
                failed = result.is_err();
                futures::future::ready(go)
            })
            .boxed()
    }
}

/// `load` and `lazy_load` are Python's `load` and `lazy_load`: every page
/// is fetched first (a failure ends the load before any document), then the
/// documents come in the order of the URLs, whatever `preserve_order` says.
#[async_trait]
impl BaseLoader for AsyncHtmlLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        stream::once(async move { self.fetch_all(&self.web_paths).await })
            .flat_map(move |texts| -> BoxStream<'_, Result<Document>> {
                match texts {
                    Ok(texts) => {
                        let mut failed = false;
                        stream::iter(self.web_paths.iter().zip(texts))
                            .map(move |(url, text)| self.to_document(url, text))
                            .take_while(move |result| {
                                let go = !failed;
                                failed = result.is_err();
                                futures::future::ready(go)
                            })
                            .boxed()
                    }
                    Err(error) => stream::once(async move { Err(error) }).boxed(),
                }
            })
            .boxed()
    }
}
