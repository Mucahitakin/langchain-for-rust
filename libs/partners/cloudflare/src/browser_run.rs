//! Cloudflare Browser Run (Browser Rendering REST API): Python's
//! `CloudflareBrowserRunLoader` and `CloudflareBrowserRunTool`.

use std::fmt;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::Engine as _;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::utils::RetryPolicy;
use langchain_core::utils::python::repr_value;
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value, json};

use crate::API_BASE_URL;
use crate::common::{check_account_id, check_segment, env, py_json};

const PROVIDER: &str = "cloudflare";

/// Default deadline of one request, Python's `DEFAULT_REQUEST_TIMEOUT`.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
const DEFAULT_CRAWL_POLL_INTERVAL: Duration = Duration::from_secs(2);
const DEFAULT_CRAWL_TIMEOUT: Duration = Duration::from_secs(300);
const DEFAULT_CRAWL_LIMIT: i64 = 10;
const DEFAULT_CRAWL_DEPTH: i64 = 2;

const CRAWL_TERMINAL_STATUSES: [&str; 5] = [
    "completed",
    "errored",
    "cancelled_by_user",
    "cancelled_due_to_timeout",
    "cancelled_due_to_limits",
];

const NO_ACCOUNT_ID_SET: &str = "A Cloudflare account ID must be provided either through the \
     account_id parameter or CF_ACCOUNT_ID environment variable. Alternatively, when running in \
     a Python Worker, you can pass the 'binding' parameter (env.VECTORIZE) instead.";

const INSUFFICIENT_BROWSER_RUN_TOKEN: &str = "A Cloudflare API token with Browser Rendering – \
     Edit permission must be provided either through the api_token parameter or the CF_API_TOKEN \
     / CF_AI_API_TOKEN environment variable. Alternatively, when running in a Python Worker, you \
     can pass the 'binding' parameter (env.BROWSER) instead -- note the binding does not support \
     crawl mode, which is REST-only.";

/// The page options every Browser Run endpoint takes, Python's
/// `_build_shared_options`. Each is sent only when set.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BrowserRunOptions {
    /// `gotoOptions`, for example `{"waitUntil": "networkidle0"}`.
    pub goto_options: Option<Map<String, Value>>,
    /// `viewport`, for example `{"width": 1280, "height": 720}`.
    pub viewport: Option<Map<String, Value>>,
    /// `waitForSelector`, for example `{"selector": "#main"}`.
    pub wait_for_selector: Option<Map<String, Value>>,
    /// `cookies`.
    pub cookies: Option<Vec<Value>>,
    /// `setExtraHTTPHeaders`.
    pub extra_headers: Option<Map<String, Value>>,
    /// `rejectResourceTypes`, for example `["image", "font"]`.
    pub reject_resource_types: Option<Vec<String>>,
}

impl BrowserRunOptions {
    fn apply(&self, body: &mut Map<String, Value>) {
        let mut put = |key: &str, value: Option<Value>| {
            if let Some(value) = value {
                body.insert(key.into(), value);
            }
        };
        put("gotoOptions", self.goto_options.clone().map(Value::Object));
        put("viewport", self.viewport.clone().map(Value::Object));
        put("waitForSelector", self.wait_for_selector.clone().map(Value::Object));
        put("cookies", self.cookies.clone().map(Value::Array));
        put("setExtraHTTPHeaders", self.extra_headers.clone().map(Value::Object));
        put("rejectResourceTypes", self.reject_resource_types.as_ref().map(|t| json!(t)));
    }
}

/// The REST connection shared by the loader and the tool.
#[derive(Clone)]
struct Connection {
    http: HttpClient,
    account_id: String,
    browser: Option<String>,
}

impl Connection {
    fn new(account_id: &str, token: &SecretString, config: HttpConfig) -> Result<Self> {
        if account_id.trim().is_empty() {
            return Err(Error::Config(NO_ACCOUNT_ID_SET.into()));
        }
        let account_id = check_account_id(account_id)?;
        let token = token.expose().trim();
        if token.is_empty() {
            return Err(Error::Config(INSUFFICIENT_BROWSER_RUN_TOKEN.into()));
        }
        let http = HttpClient::new(PROVIDER, config)?.with_secret(
            "authorization",
            "Bearer ",
            &SecretString::new(token),
        )?;
        Ok(Self { http, account_id, browser: None })
    }

    /// `CF_ACCOUNT_ID` and `CF_API_TOKEN` (else `CF_AI_API_TOKEN`).
    fn from_env() -> Result<(String, SecretString)> {
        let account = env(crate::ACCOUNT_ID_VARIABLE).unwrap_or_default();
        let token = env(crate::API_TOKEN_VARIABLE)
            .or_else(|| env(crate::AI_API_TOKEN_VARIABLE))
            .unwrap_or_default();
        Ok((account, SecretString::new(token)))
    }

    fn set_browser(&mut self, browser: Option<&str>) -> Result<()> {
        match browser {
            None => self.browser = None,
            Some("kitesurf") => self.browser = Some("kitesurf".into()),
            Some(other) => {
                return Err(Error::InvalidInput(format!(
                    "browser must be 'kitesurf' or None, got {other:?}"
                )));
            }
        }
        Ok(())
    }

    /// The path of an endpoint, with `?browser=` when set, like Python's
    /// `_build_browser_run_url`.
    fn path(&self, endpoint: &str, with_browser: bool) -> String {
        let mut path = format!("/accounts/{}/browser-rendering/{endpoint}", self.account_id);
        if let (true, Some(browser)) = (with_browser, &self.browser) {
            path.push_str("?browser=");
            path.push_str(browser);
        }
        path
    }

    async fn post(&self, path: &str, body: &Value) -> Result<langchain_http::RawResponse> {
        let bytes = serde_json::to_vec(body)
            .map_err(|e| Error::InvalidInput(format!("the body cannot be encoded: {e}")))?;
        self.http.send_raw("POST", path, Some(("application/json", bytes.into()))).await
    }

    async fn get(&self, path: &str) -> Result<Value> {
        let reply = self.http.send_raw("GET", path, None).await?;
        parse(&reply.body)
    }
}

fn parse(body: &[u8]) -> Result<Value> {
    serde_json::from_slice(body)
        .map_err(|e| Error::Parse(format!("unexpected Browser Run response: {e}")))
}

/// Fails on a reply with `"success": false`, like Python's
/// `_check_api_response`.
fn check_api_response(data: &Value) -> Result<()> {
    if let Value::Object(map) = data {
        let success = map.get("success").is_none_or(truthy);
        if !success {
            let errors = map.get("errors").cloned().unwrap_or_else(|| json!([]));
            return Err(Error::Value(format!("Browser Run API error: {}", repr_value(&errors))));
        }
    }
    Ok(())
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|n| n != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `str()` of a value.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => repr_value(other),
    }
}

/// `data.get(key, {})` that also reads `null` as empty.
fn object_or_empty(value: Option<&Value>) -> Map<String, Value> {
    value.and_then(Value::as_object).cloned().unwrap_or_default()
}

fn page_text(value: Value) -> Result<String> {
    match value {
        Value::String(text) => Ok(text),
        other => {
            Err(Error::Value(format!("page_content must be a string, got {}", repr_value(&other))))
        }
    }
}

fn document(page_content: String, pairs: Vec<(&str, Value)>) -> Document {
    let metadata = pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    Document { id: None, page_content, metadata }
}

/// What the loader fetches for each URL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BrowserRunLoaderMode {
    /// `/markdown`: one document of markdown per URL.
    #[default]
    Markdown,
    /// `/crawl`: a crawl job from each URL, one document per page.
    Crawl,
    /// `/scrape`: one document per element selector with text.
    Scrape,
    /// `/content`: one document of rendered HTML per URL.
    Content,
}

impl BrowserRunLoaderMode {
    fn name(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Crawl => "crawl",
            Self::Scrape => "scrape",
            Self::Content => "content",
        }
    }
}

/// Loads web pages rendered by Cloudflare Browser Run as documents, like
/// Python's `CloudflareBrowserRunLoader` over the REST API.
///
/// Metadata: `source` and `mode`; scrape adds `selector`, crawl adds
/// `title` and `status_code`.
#[derive(Clone)]
pub struct CloudflareBrowserRunLoader {
    connection: Connection,
    urls: Vec<String>,
    mode: BrowserRunLoaderMode,
    crawl_limit: i64,
    crawl_depth: i64,
    crawl_poll_interval: Duration,
    crawl_timeout: Duration,
    crawl_formats: Vec<String>,
    crawl_options: Option<Map<String, Value>>,
    elements: Option<Vec<Value>>,
    options: BrowserRunOptions,
}

impl fmt::Debug for CloudflareBrowserRunLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudflareBrowserRunLoader")
            .field("urls", &self.urls)
            .field("mode", &self.mode)
            .field("crawl_limit", &self.crawl_limit)
            .field("crawl_depth", &self.crawl_depth)
            .field("browser", &self.connection.browser)
            .finish_non_exhaustive()
    }
}

/// The default config: the API root, a 60 second deadline and, like
/// Python's `requests` calls, no retries.
fn default_config() -> HttpConfig {
    let mut config = HttpConfig::new(API_BASE_URL);
    config.timeout = DEFAULT_REQUEST_TIMEOUT;
    config.retry = RetryPolicy::none();
    config
}

impl CloudflareBrowserRunLoader {
    /// A loader of `urls` for the account `account_id`.
    pub fn new(
        urls: Vec<String>,
        account_id: &str,
        api_token: &SecretString,
        mode: BrowserRunLoaderMode,
    ) -> Result<Self> {
        Self::with_config(urls, account_id, api_token, mode, default_config())
    }

    /// Reads `CF_ACCOUNT_ID` and `CF_API_TOKEN` (else `CF_AI_API_TOKEN`).
    pub fn from_env(urls: Vec<String>, mode: BrowserRunLoaderMode) -> Result<Self> {
        let (account, token) = Connection::from_env()?;
        Self::new(urls, &account, &token, mode)
    }

    /// Uses another API root (`config.base_url`) or other limits.
    pub fn with_config(
        urls: Vec<String>,
        account_id: &str,
        api_token: &SecretString,
        mode: BrowserRunLoaderMode,
        config: HttpConfig,
    ) -> Result<Self> {
        Ok(Self {
            connection: Connection::new(account_id, api_token, config)?,
            urls,
            mode,
            crawl_limit: DEFAULT_CRAWL_LIMIT,
            crawl_depth: DEFAULT_CRAWL_DEPTH,
            crawl_poll_interval: DEFAULT_CRAWL_POLL_INTERVAL,
            crawl_timeout: DEFAULT_CRAWL_TIMEOUT,
            crawl_formats: vec!["markdown".into()],
            crawl_options: None,
            elements: None,
            options: BrowserRunOptions::default(),
        })
    }

    /// Most pages a crawl visits (10 by default).
    #[must_use]
    pub fn with_crawl_limit(mut self, limit: i64) -> Self {
        self.crawl_limit = limit;
        self
    }

    /// Most link depth of a crawl (2 by default).
    #[must_use]
    pub fn with_crawl_depth(mut self, depth: i64) -> Self {
        self.crawl_depth = depth;
        self
    }

    /// Time between status checks of a crawl job (2 seconds by default).
    #[must_use]
    pub fn with_crawl_poll_interval(mut self, interval: Duration) -> Self {
        self.crawl_poll_interval = interval;
        self
    }

    /// Longest wait for a crawl job (300 seconds by default); past it the
    /// pages done so far are returned with a warning, as in Python.
    #[must_use]
    pub fn with_crawl_timeout(mut self, timeout: Duration) -> Self {
        self.crawl_timeout = timeout;
        self
    }

    /// The `formats` of a crawl (`["markdown"]` by default).
    #[must_use]
    pub fn with_crawl_formats(mut self, formats: Vec<String>) -> Self {
        self.crawl_formats = formats;
        self
    }

    /// More fields of the crawl body, which override the others.
    #[must_use]
    pub fn with_crawl_options(mut self, options: Map<String, Value>) -> Self {
        self.crawl_options = Some(options);
        self
    }

    /// The `elements` of a scrape (`[{"selector": "body"}]` when unset or
    /// empty).
    #[must_use]
    pub fn with_elements(mut self, elements: Vec<Value>) -> Self {
        self.elements = Some(elements);
        self
    }

    /// The page options sent with every request.
    #[must_use]
    pub fn with_options(mut self, options: BrowserRunOptions) -> Self {
        self.options = options;
        self
    }

    /// An alternate browser runtime: only `kitesurf` exists.
    pub fn with_browser(mut self, browser: Option<&str>) -> Result<Self> {
        self.connection.set_browser(browser)?;
        Ok(self)
    }

    fn shared_body(&self, url: &str) -> Map<String, Value> {
        let mut body = Map::new();
        body.insert("url".into(), json!(url));
        self.options.apply(&mut body);
        body
    }

    async fn fetch_one(&self, url: &str) -> Result<Vec<Document>> {
        match self.mode {
            BrowserRunLoaderMode::Markdown | BrowserRunLoaderMode::Content => {
                let mode = self.mode.name();
                let path = self.connection.path(mode, true);
                let reply =
                    self.connection.post(&path, &Value::Object(self.shared_body(url))).await?;
                let data = parse(&reply.body)?;
                check_api_response(&data)?;
                let fallback = if self.mode == BrowserRunLoaderMode::Content {
                    json!(String::from_utf8_lossy(&reply.body))
                } else {
                    json!("")
                };
                let content = data.get("result").cloned().unwrap_or(fallback);
                Ok(vec![document(
                    page_text(content)?,
                    vec![("source", json!(url)), ("mode", json!(mode))],
                )])
            }
            BrowserRunLoaderMode::Scrape => {
                let mut body = Map::new();
                body.insert("url".into(), json!(url));
                let elements = match &self.elements {
                    Some(elements) if !elements.is_empty() => elements.clone(),
                    _ => vec![json!({"selector": "body"})],
                };
                body.insert("elements".into(), Value::Array(elements));
                self.options.apply(&mut body);
                let path = self.connection.path("scrape", true);
                let reply = self.connection.post(&path, &Value::Object(body)).await?;
                let data = parse(&reply.body)?;
                check_api_response(&data)?;
                Ok(parse_scrape_result(&data, url))
            }
            BrowserRunLoaderMode::Crawl => self.fetch_crawl(url).await,
        }
    }

    fn crawl_body(&self, url: &str) -> Value {
        let mut body = Map::new();
        body.insert("url".into(), json!(url));
        body.insert("limit".into(), json!(self.crawl_limit));
        body.insert("depth".into(), json!(self.crawl_depth));
        body.insert("formats".into(), json!(self.crawl_formats));
        self.options.apply(&mut body);
        if let Some(options) = &self.crawl_options {
            for (key, value) in options {
                body.insert(key.clone(), value.clone());
            }
        }
        Value::Object(body)
    }

    async fn fetch_crawl(&self, url: &str) -> Result<Vec<Document>> {
        let crawl_path = self.connection.path("crawl", true);
        let reply = self.connection.post(&crawl_path, &self.crawl_body(url)).await?;
        let job_id = parse(&reply.body)?.get("result").cloned().unwrap_or_else(|| json!(""));
        if !truthy(&job_id) {
            return Ok(Vec::new());
        }
        let job_id = check_segment("crawl job id", &python_str(&job_id))?;
        let results_path = format!("{}/{job_id}", self.connection.path("crawl", false));
        let started = Instant::now();
        loop {
            if started.elapsed() > self.crawl_timeout {
                tracing::warn!(
                    "Crawl for {url} timed out after {}s. Returning partial results.",
                    self.crawl_timeout.as_secs_f64()
                );
                break;
            }
            let poll = self.connection.get(&results_path).await?;
            let status = object_or_empty(poll.get("result"))
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            if CRAWL_TERMINAL_STATUSES.contains(&status.as_str()) {
                break;
            }
            tokio::time::sleep(self.crawl_poll_interval).await;
        }
        let mut documents = Vec::new();
        let mut cursor: Option<Value> = None;
        loop {
            let path = match &cursor {
                Some(cursor) => {
                    format!("{results_path}?cursor={}", percent_encode(&python_str(cursor)))
                }
                None => results_path.clone(),
            };
            let page = object_or_empty(self.connection.get(&path).await?.get("result"));
            documents.extend(parse_crawl_records(&page, url));
            match page.get("cursor") {
                None | Some(Value::Null) => break,
                Some(next) if Some(next) == cursor.as_ref() => break,
                Some(next) => cursor = Some(next.clone()),
            }
        }
        Ok(documents)
    }
}

fn percent_encode(text: &str) -> String {
    let mut out = String::new();
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Python's `_parse_scrape_result`.
fn parse_scrape_result(data: &Value, url: &str) -> Vec<Document> {
    let groups = data.get("result").and_then(Value::as_array).cloned().unwrap_or_default();
    groups
        .iter()
        .filter_map(|group| {
            let selector = group.get("selector").cloned().unwrap_or_else(|| json!(""));
            let texts: Vec<String> = group
                .get("results")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|r| r.get("text"))
                .filter(|t| truthy(t))
                .map(python_str)
                .collect();
            let combined = texts.join("\n");
            (!combined.is_empty()).then(|| {
                document(
                    combined,
                    vec![("source", json!(url)), ("mode", json!("scrape")), ("selector", selector)],
                )
            })
        })
        .collect()
}

/// Python's `_parse_crawl_records`.
fn parse_crawl_records(page: &Map<String, Value>, seed_url: &str) -> Vec<Document> {
    let records = page.get("records").and_then(Value::as_array).cloned().unwrap_or_default();
    records
        .iter()
        .filter(|record| record.get("status").and_then(Value::as_str) == Some("completed"))
        .filter_map(|record| {
            let mut content = ["markdown", "html"]
                .iter()
                .filter_map(|key| record.get(*key))
                .find(|v| truthy(v))
                .map(python_str)
                .unwrap_or_default();
            if content.is_empty()
                && let Some(value) = record.get("json").filter(|v| !v.is_null())
            {
                content = py_json(value, None);
            }
            if content.is_empty() {
                return None;
            }
            let meta = object_or_empty(record.get("metadata"));
            Some(document(
                content,
                vec![
                    ("source", record.get("url").cloned().unwrap_or_else(|| json!(seed_url))),
                    ("mode", json!("crawl")),
                    ("title", meta.get("title").cloned().unwrap_or_else(|| json!(""))),
                    ("status_code", meta.get("status").cloned().unwrap_or_else(|| json!(0))),
                ],
            ))
        })
        .collect()
}

#[async_trait]
impl BaseLoader for CloudflareBrowserRunLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let mut documents = Vec::new();
        for url in &self.urls {
            documents.extend(self.fetch_one(url).await?);
        }
        Ok(documents)
    }

    /// Fetches the URLs one by one, yielding each URL's documents.
    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        stream::iter(&self.urls)
            .then(move |url| self.fetch_one(url))
            .flat_map(|result| match result {
                Ok(documents) => stream::iter(documents.into_iter().map(Ok)).boxed(),
                Err(error) => stream::iter([Err(error)]).boxed(),
            })
            .boxed()
    }
}

/// What the tool returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BrowserRunToolMode {
    /// The page as markdown.
    #[default]
    Markdown,
    /// Structured JSON extracted by AI.
    Json,
    /// The links of the page, one per line.
    Links,
    /// A PNG screenshot, base64-encoded.
    Screenshot,
    /// A PDF, base64-encoded.
    Pdf,
    /// Several formats in one call, as JSON.
    Snapshot,
    /// The accessibility tree, as JSON.
    AccessibilityTree,
}

impl BrowserRunToolMode {
    fn name(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Json => "json",
            Self::Links => "links",
            Self::Screenshot => "screenshot",
            Self::Pdf => "pdf",
            Self::Snapshot => "snapshot",
            Self::AccessibilityTree => "accessibility_tree",
        }
    }

    /// The endpoint, Python's `QUICK_ACTION_NAMES`.
    fn action(self) -> &'static str {
        match self {
            Self::AccessibilityTree => "accessibilityTree",
            other => other.name(),
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::Markdown => {
                "Fetch a web page and return its content as clean markdown. Input must be a URL \
                 string."
            }
            Self::Json => {
                "Extract structured JSON data from a web page using AI. Input must be a URL \
                 string."
            }
            Self::Links => {
                "Discover and return all links found on a web page. Input must be a URL string."
            }
            Self::Screenshot => {
                "Capture a screenshot of a web page and return it as base64-encoded PNG. Input \
                 must be a URL string."
            }
            Self::Pdf => {
                "Generate a PDF of a web page and return it as base64-encoded data. Input must \
                 be a URL string."
            }
            Self::Snapshot => {
                "Capture multiple page formats (markdown, screenshot, HTML, accessibility tree) \
                 in a single call and return them as JSON. Input must be a URL string."
            }
            Self::AccessibilityTree => {
                "Return the web page's accessibility tree (roles, names, states, hierarchy) as \
                 JSON. Input must be a URL string."
            }
        }
    }
}

/// Renders one web page with Cloudflare Browser Run, like Python's
/// `CloudflareBrowserRunTool` over the REST API. The tool is named
/// `cloudflare_browser_run_<mode>` and takes one argument, `url`.
#[derive(Clone)]
pub struct CloudflareBrowserRunTool {
    connection: Connection,
    definition: ToolDefinition,
    mode: BrowserRunToolMode,
    json_prompt: Option<String>,
    json_response_format: Option<Map<String, Value>>,
    snapshot_formats: Vec<String>,
    accessibility_tree_root: Option<String>,
    accessibility_tree_interesting_only: Option<bool>,
    options: BrowserRunOptions,
}

impl fmt::Debug for CloudflareBrowserRunTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudflareBrowserRunTool")
            .field("name", &self.definition.name)
            .field("mode", &self.mode)
            .field("browser", &self.connection.browser)
            .finish_non_exhaustive()
    }
}

impl CloudflareBrowserRunTool {
    /// The tool for the account `account_id`.
    pub fn new(
        account_id: &str,
        api_token: &SecretString,
        mode: BrowserRunToolMode,
    ) -> Result<Self> {
        Self::with_config(account_id, api_token, mode, default_config())
    }

    /// Reads `CF_ACCOUNT_ID` and `CF_API_TOKEN` (else `CF_AI_API_TOKEN`).
    pub fn from_env(mode: BrowserRunToolMode) -> Result<Self> {
        let (account, token) = Connection::from_env()?;
        Self::new(&account, &token, mode)
    }

    /// Uses another API root (`config.base_url`) or other limits.
    pub fn with_config(
        account_id: &str,
        api_token: &SecretString,
        mode: BrowserRunToolMode,
        config: HttpConfig,
    ) -> Result<Self> {
        let definition = ToolDefinition {
            name: format!("cloudflare_browser_run_{}", mode.name()),
            description: mode.description().into(),
            parameters: json!({
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            }),
        };
        Ok(Self {
            connection: Connection::new(account_id, api_token, config)?,
            definition,
            mode,
            json_prompt: None,
            json_response_format: None,
            snapshot_formats: vec!["markdown".into(), "screenshot".into()],
            accessibility_tree_root: None,
            accessibility_tree_interesting_only: None,
            options: BrowserRunOptions::default(),
        })
    }

    /// The `prompt` of the `json` mode.
    #[must_use]
    pub fn with_json_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.json_prompt = Some(prompt.into());
        self
    }

    /// The `response_format` (a JSON schema) of the `json` mode.
    #[must_use]
    pub fn with_json_response_format(mut self, format: Map<String, Value>) -> Self {
        self.json_response_format = Some(format);
        self
    }

    /// The `formats` of the `snapshot` mode (`["markdown", "screenshot"]`
    /// by default).
    #[must_use]
    pub fn with_snapshot_formats(mut self, formats: Vec<String>) -> Self {
        self.snapshot_formats = formats;
        self
    }

    /// The `root` selector of the `accessibility_tree` mode.
    #[must_use]
    pub fn with_accessibility_tree_root(mut self, root: impl Into<String>) -> Self {
        self.accessibility_tree_root = Some(root.into());
        self
    }

    /// The `interestingOnly` flag of the `accessibility_tree` mode.
    #[must_use]
    pub fn with_accessibility_tree_interesting_only(mut self, only: bool) -> Self {
        self.accessibility_tree_interesting_only = Some(only);
        self
    }

    /// The page options sent with every request.
    #[must_use]
    pub fn with_options(mut self, options: BrowserRunOptions) -> Self {
        self.options = options;
        self
    }

    /// An alternate browser runtime: only `kitesurf` exists.
    pub fn with_browser(mut self, browser: Option<&str>) -> Result<Self> {
        self.connection.set_browser(browser)?;
        Ok(self)
    }

    fn action_body(&self, url: &str) -> Value {
        let mut body = Map::new();
        body.insert("url".into(), json!(url));
        self.options.apply(&mut body);
        match self.mode {
            BrowserRunToolMode::Json => {
                if let Some(prompt) = self.json_prompt.as_ref().filter(|p| !p.is_empty()) {
                    body.insert("prompt".into(), json!(prompt));
                }
                if let Some(format) = self.json_response_format.as_ref().filter(|f| !f.is_empty()) {
                    body.insert("response_format".into(), Value::Object(format.clone()));
                }
            }
            BrowserRunToolMode::Snapshot => {
                body.insert("formats".into(), json!(self.snapshot_formats));
            }
            BrowserRunToolMode::AccessibilityTree => {
                if let Some(root) = &self.accessibility_tree_root {
                    body.insert("root".into(), json!(root));
                }
                if let Some(only) = self.accessibility_tree_interesting_only {
                    body.insert("interestingOnly".into(), json!(only));
                }
            }
            _ => {}
        }
        Value::Object(body)
    }

    /// Python's `_format_result`.
    fn format_result(&self, data: &Value) -> Result<String> {
        match self.mode {
            BrowserRunToolMode::Markdown => {
                Ok(data.get("result").map(python_str).unwrap_or_default())
            }
            BrowserRunToolMode::Links => {
                let links = data.get("result").cloned().unwrap_or_else(|| json!([]));
                let Value::Array(links) = links else {
                    return Err(Error::Value(format!(
                        "can only join an iterable of strings, got {}",
                        repr_value(&links)
                    )));
                };
                let links: Option<Vec<&str>> = links.iter().map(Value::as_str).collect();
                links
                    .map(|l| l.join("\n"))
                    .ok_or_else(|| Error::Value("sequence item: expected str instance".into()))
            }
            _ => {
                let result = data.get("result").cloned().unwrap_or_else(|| json!({}));
                Ok(match result {
                    Value::Object(_) | Value::Array(_) => py_json(&result, Some(2)),
                    other => python_str(&other),
                })
            }
        }
    }
}

/// Pydantic's `ValidationError` text for the tool's one argument.
fn url_argument(args: &Value, title: &str) -> Result<String> {
    let line = |loc: &str, kind: &str, message: &str, input: &Value| {
        let kind_name = match input {
            Value::Null => "NoneType",
            Value::Bool(_) => "bool",
            Value::Number(n) if n.is_f64() => "float",
            Value::Number(_) => "int",
            Value::String(_) => "str",
            Value::Array(_) => "list",
            Value::Object(_) => "dict",
        };
        Error::InvalidInput(format!(
            "1 validation error for {title}\n{loc}  {message} [type={kind}, input_value={}, \
             input_type={kind_name}]\n    For further information visit \
             https://errors.pydantic.dev/2.14/v/{kind}",
            repr_value(input)
        ))
    };
    match args {
        // A plain string is the tool input itself, as LangChain allows for
        // one-argument tools.
        Value::String(url) => Ok(url.clone()),
        Value::Object(map) => match map.get("url") {
            Some(Value::String(url)) => Ok(url.clone()),
            Some(other) => {
                Err(line("url\n", "string_type", "Input should be a valid string", other))
            }
            None => Err(line("url\n", "missing", "Field required", args)),
        },
        other => Err(line(
            "",
            "model_type",
            &format!("Input should be a valid dictionary or instance of {title}"),
            other,
        )),
    }
}

#[async_trait]
impl Tool for CloudflareBrowserRunTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let url = url_argument(&args, &self.definition.name)?;
        let path = self.connection.path(self.mode.action(), true);
        let reply = self.connection.post(&path, &self.action_body(&url)).await?;
        if matches!(self.mode, BrowserRunToolMode::Screenshot | BrowserRunToolMode::Pdf) {
            let content_type = reply.header("content-type").unwrap_or_default();
            if content_type.contains("application/json") || content_type.contains("text/html") {
                let data = parse(&reply.body)?;
                check_api_response(&data)?;
                return Err(Error::Value(format!(
                    "Browser Run returned {content_type} instead of binary data: {}",
                    repr_value(&data)
                )));
            }
            return Ok(base64::engine::general_purpose::STANDARD.encode(&reply.body));
        }
        let data = parse(&reply.body)?;
        check_api_response(&data)?;
        self.format_result(&data)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn parses_scrape_and_crawl_like_python() {
        let data = json!({"result": [
            {"selector": "h1", "results": [{"text": "a"}, {"text": ""}, {"text": "b"}]},
            {"selector": "p", "results": []}
        ]});
        let docs = parse_scrape_result(&data, "u");
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].page_content, "a\nb");
        assert_eq!(docs[0].metadata["selector"], "h1");
        let page = json!({"records": [
            {"status": "completed", "url": "x", "markdown": "", "json": {"k": "é"}, "metadata": {"title": "T", "status": 200}},
            {"status": "errored", "markdown": "m"},
            {"status": "completed", "html": "<p>"}
        ]});
        let docs = parse_crawl_records(page.as_object().unwrap(), "seed");
        assert_eq!(docs[0].page_content, "{\"k\": \"\\u00e9\"}");
        assert_eq!(docs[0].metadata["status_code"], 200);
        assert_eq!(docs[1].metadata["source"], "seed");
        assert_eq!(docs[1].metadata["title"], "");
    }

    #[test]
    fn checks_replies_and_arguments() {
        let error =
            check_api_response(&json!({"success": false, "errors": [{"code": 1}]})).unwrap_err();
        assert_eq!(error.to_string(), "Browser Run API error: [{'code': 1}]");
        assert!(check_api_response(&json!({"result": 1})).is_ok());
        let error = url_argument(&json!({}), "cloudflare_browser_run_links").unwrap_err();
        assert_eq!(
            error.to_string(),
            "invalid input: 1 validation error for cloudflare_browser_run_links\nurl\n  Field \
             required [type=missing, input_value={}, input_type=dict]\n    For further \
             information visit https://errors.pydantic.dev/2.14/v/missing"
        );
        assert_eq!(url_argument(&json!("https://a"), "t").unwrap(), "https://a");
    }
}
