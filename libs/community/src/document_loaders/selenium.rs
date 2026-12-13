//! Web pages loaded by a browser under WebDriver (Selenium) and parsed like
//! Unstructured does, `SeleniumURLLoader` of LangChain's
//! `langchain_community`.

use std::fmt;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::{BaseLoader, Document, Error, Result};
use serde_json::{Map, Value, json};
use tokio::process::{Child, Command};

use super::unstructured_html::{HtmlOptions, partition_html};

/// How long a driver may take to become ready, Selenium's
/// `Service._start_timeout`.
const DRIVER_START: Duration = Duration::from_secs(30);

/// The documentation link Selenium appends to `NoSuchDriverException`.
const DRIVER_LOCATION_HELP: &str = "For documentation on this error, please visit: \
    https://www.selenium.dev/documentation/webdriver/troubleshooting/errors/driver_location";

/// The browser a [`SeleniumUrlLoader`] drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeleniumBrowser {
    /// Chrome, through `chromedriver`.
    Chrome,
    /// Firefox, through `geckodriver`.
    Firefox,
}

impl SeleniumBrowser {
    /// `browser`, as Python reads it (case-insensitive `chrome` or
    /// `firefox`).
    pub fn parse(browser: &str) -> Result<Self> {
        match browser.to_lowercase().as_str() {
            "chrome" => Ok(Self::Chrome),
            "firefox" => Ok(Self::Firefox),
            _ => Err(Error::Value("Invalid browser specified. Use 'chrome' or 'firefox'.".into())),
        }
    }

    fn driver(self) -> &'static str {
        match self {
            Self::Chrome => "chromedriver",
            Self::Firefox => "geckodriver",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Chrome => "chrome",
            Self::Firefox => "firefox",
        }
    }

    /// The variable that names the driver, `driver_path_env_key`.
    fn driver_env(self) -> &'static str {
        match self {
            Self::Chrome => "SE_CHROMEDRIVER",
            Self::Firefox => "SE_GECKODRIVER",
        }
    }
}

/// Loads web pages with Chrome or Firefox under WebDriver, which runs their
/// JavaScript, and parses their HTML as Unstructured does: Python's
/// `SeleniumURLLoader`.
///
/// One browser session serves all URLs. For each URL the document is the
/// text of the elements `partition_html` finds in the page source, joined
/// by blank lines; its metadata holds `source`, `title`, `description` (of
/// `<meta name="description">`) and `language` (`lang` of `<html>`), with
/// Python's `No title found.`-style texts when missing. A URL that fails is
/// logged and skipped (`continue_on_failure`, on by default).
///
/// The browser starts with `arguments`, then, when headless (the default),
/// `--headless` (and `--no-sandbox` for Chrome), and with `binary_location`
/// as its executable when given. The driver is found as Selenium 4 finds it:
/// the variable `SE_CHROMEDRIVER` (`SE_GECKODRIVER`), else `executable_path`,
/// else Selenium Manager, which finds or downloads the driver and the browser
/// (`SE_MANAGER_PATH`, else `selenium-manager` on `PATH`; it comes with
/// Python's `selenium` package and with Selenium's releases). Without
/// Selenium Manager, a driver on `PATH` or in its cache (`~/.cache/selenium`,
/// or `SE_CACHE_PATH`) is used.
#[derive(Debug, Clone)]
pub struct SeleniumUrlLoader {
    urls: Vec<String>,
    continue_on_failure: bool,
    browser: SeleniumBrowser,
    binary_location: Option<String>,
    executable_path: Option<PathBuf>,
    headless: bool,
    arguments: Vec<String>,
}

impl SeleniumUrlLoader {
    /// A loader of `urls` with Python's defaults: Chrome, headless,
    /// continuing on failure.
    pub fn new<S: Into<String>>(urls: impl IntoIterator<Item = S>) -> Self {
        Self {
            urls: urls.into_iter().map(Into::into).collect(),
            continue_on_failure: true,
            browser: SeleniumBrowser::Chrome,
            binary_location: None,
            executable_path: None,
            headless: true,
            arguments: Vec::new(),
        }
    }

    /// Whether a URL that fails is logged and skipped (`continue_on_failure`).
    #[must_use]
    pub fn with_continue_on_failure(mut self, continue_on_failure: bool) -> Self {
        self.continue_on_failure = continue_on_failure;
        self
    }

    /// The browser (`browser`).
    #[must_use]
    pub fn with_browser(mut self, browser: SeleniumBrowser) -> Self {
        self.browser = browser;
        self
    }

    /// The browser's executable (`binary_location`).
    #[must_use]
    pub fn with_binary_location(mut self, path: impl Into<String>) -> Self {
        self.binary_location = Some(path.into());
        self
    }

    /// The driver's executable (`executable_path`).
    #[must_use]
    pub fn with_executable_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.executable_path = Some(path.into());
        self
    }

    /// Whether the browser runs without a window (`headless`).
    #[must_use]
    pub fn with_headless(mut self, headless: bool) -> Self {
        self.headless = headless;
        self
    }

    /// Command-line arguments of the browser (`arguments`).
    #[must_use]
    pub fn with_arguments<S: Into<String>>(
        mut self,
        arguments: impl IntoIterator<Item = S>,
    ) -> Self {
        self.arguments = arguments.into_iter().map(Into::into).collect();
        self
    }

    /// The W3C capabilities Selenium's options give, the browser's
    /// executable being `binary`.
    fn capabilities(&self, binary: Option<&str>) -> Result<Value> {
        let mut args = Vec::new();
        for argument in &self.arguments {
            // `add_argument`.
            if argument.is_empty() {
                return Err(Error::Value("argument can not be null".into()));
            }
            args.push(argument.clone());
        }
        if self.headless {
            args.push("--headless".into());
            if self.browser == SeleniumBrowser::Chrome {
                args.push("--no-sandbox".into());
            }
        }
        let binary = binary.filter(|b| !b.is_empty());
        Ok(match self.browser {
            SeleniumBrowser::Chrome => {
                let mut options = Map::new();
                options.insert("extensions".into(), json!([]));
                if let Some(binary) = binary {
                    options.insert("binary".into(), Value::from(binary));
                }
                options.insert("args".into(), json!(args));
                json!({"browserName": "chrome", "pageLoadStrategy": "normal", "goog:chromeOptions": options})
            }
            SeleniumBrowser::Firefox => {
                let mut options = Map::new();
                if let Some(binary) = binary {
                    options.insert("binary".into(), Value::from(binary));
                }
                options.insert("prefs".into(), json!({"remote.active-protocols": 1}));
                if !args.is_empty() {
                    options.insert("args".into(), json!(args));
                }
                json!({
                    "browserName": "firefox", "acceptInsecureCerts": true,
                    "moz:debuggerAddress": true, "pageLoadStrategy": "normal",
                    "moz:firefoxOptions": options,
                })
            }
        })
    }

    /// The driver and, when Selenium Manager found it, the browser:
    /// `DriverFinder`.
    async fn find_driver(&self) -> Result<(PathBuf, Option<String>), Failure> {
        let missing = || {
            Failure::WebDriver(WebDriverError::new(format!(
                "Unable to obtain driver for {}; {DRIVER_LOCATION_HELP}",
                self.browser.name()
            )))
        };
        let given = std::env::var_os(self.browser.driver_env())
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
            .or_else(|| self.executable_path.clone().filter(|p| !p.as_os_str().is_empty()));
        if let Some(path) = given {
            return if path.is_file() { Ok((path, None)) } else { Err(missing()) };
        }
        match self.selenium_manager().await {
            Some(Ok(paths)) => return Ok(paths),
            Some(Err(error)) => {
                tracing::debug!("Selenium Manager failed: {error}");
                return Err(missing());
            }
            None => {}
        }
        let name = self.browser.driver();
        let file = if cfg!(windows) { format!("{name}.exe") } else { name.to_owned() };
        let on_path = std::env::var_os("PATH")
            .into_iter()
            .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>())
            .map(|dir| dir.join(&file))
            .find(|p| p.is_file());
        on_path.or_else(|| cached_driver(name, &file)).map(|p| (p, None)).ok_or_else(missing)
    }

    /// The driver and browser Selenium Manager gives, `None` when there is
    /// no Selenium Manager.
    async fn selenium_manager(&self) -> Option<Result<(PathBuf, Option<String>), String>> {
        let manager = match std::env::var_os("SE_MANAGER_PATH") {
            Some(path) => {
                let path = PathBuf::from(path);
                if !path.is_file() {
                    return Some(Err(format!(
                        "SE_MANAGER_PATH does not point to a file: {}",
                        path.display()
                    )));
                }
                path
            }
            None => {
                let file = if cfg!(windows) { "selenium-manager.exe" } else { "selenium-manager" };
                std::env::var_os("PATH")
                    .into_iter()
                    .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>())
                    .map(|dir| dir.join(file))
                    .find(|p| p.is_file())?
            }
        };
        let mut args = vec!["--browser".to_owned(), self.browser.name().to_owned()];
        if let Some(binary) = self.binary_location.as_deref().filter(|b| !b.is_empty()) {
            args.extend(["--browser-path".to_owned(), binary.to_owned()]);
        }
        if tracing::enabled!(tracing::Level::DEBUG) {
            args.push("--debug".into());
        }
        args.extend(["--language-binding", "python", "--output", "json"].map(str::to_owned));
        let command = std::iter::once(manager.display().to_string())
            .chain(args.iter().cloned())
            .collect::<Vec<_>>()
            .join(" ");
        let mut process = Command::new(&manager);
        process.args(&args).stdin(Stdio::null()).kill_on_drop(true);
        #[cfg(windows)]
        process.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        let Ok(output) = process.output().await else {
            return Some(Err(format!("Unsuccessful command executed: {command}")));
        };
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stdout = stdout.trim_end_matches('\n');
        let parsed: Value = if stdout.is_empty() {
            json!({"logs": [], "result": {}})
        } else {
            match serde_json::from_str(stdout) {
                Ok(parsed) => parsed,
                Err(_) => return Some(Err(format!("Unsuccessful command executed: {command}"))),
            }
        };
        for item in parsed["logs"].as_array().into_iter().flatten() {
            let message = item["message"].as_str().unwrap_or_default();
            match item["level"].as_str() {
                Some("WARN") => tracing::warn!("{message}"),
                Some("DEBUG" | "INFO") => tracing::debug!("{message}"),
                _ => {}
            }
        }
        let result = &parsed["result"];
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Some(Err(format!(
                "Unsuccessful command executed: {command}; code: {}\n{result}\n{}",
                output.status.code().unwrap_or(-1),
                stderr.trim_end_matches('\n')
            )));
        }
        let path = |key: &str| result[key].as_str().map(PathBuf::from).filter(|p| p.is_file());
        let Some(driver) = path("driver_path") else {
            return Some(Err(format!(
                "The driver path is not a valid file: {}",
                result["driver_path"]
            )));
        };
        let Some(browser) = path("browser_path") else {
            return Some(Err(format!(
                "The browser path is not a valid file: {}",
                result["browser_path"]
            )));
        };
        Some(Ok((driver, Some(browser.display().to_string()))))
    }

    async fn metadata(session: &Session, url: &str) -> Result<Map<String, Value>, Failure> {
        {
            let mut metadata = Map::new();
            metadata.insert("source".into(), Value::from(url));
            metadata.insert("title".into(), Value::from("No title found."));
            metadata.insert("description".into(), Value::from("No description found."));
            metadata.insert("language".into(), Value::from("No language found."));
            let title = session.command("GET", "title", None).await?;
            if let Some(title) = title.as_str().filter(|t| !t.is_empty()) {
                metadata.insert("title".into(), Value::from(title));
            }
            if let Some(element) = session.find("xpath", "//meta[@name=\"description\"]").await? {
                let content = session.attribute(&element, "content").await?;
                metadata.insert(
                    "description".into(),
                    Value::from(
                        content
                            .filter(|c| !c.is_empty())
                            .unwrap_or_else(|| "No description found.".into()),
                    ),
                );
            }
            if let Some(element) = session.find("tag name", "html").await? {
                let lang = session.attribute(&element, "lang").await?;
                metadata.insert(
                    "language".into(),
                    Value::from(
                        lang.filter(|l| !l.is_empty())
                            .unwrap_or_else(|| "No language found.".into()),
                    ),
                );
            }
            Ok(metadata)
        }
    }

    async fn load_url(&self, session: &Session, url: &str) -> Result<Document, Failure> {
        session.command("POST", "url", Some(json!({"url": url}))).await?;
        let source = session.command("GET", "source", None).await?;
        let source = source.as_str().unwrap_or_default();
        let elements = partition_html(source, HtmlOptions::default())?;
        let text = elements.iter().map(|e| e.text.as_str()).collect::<Vec<_>>().join("\n\n");
        let metadata = Self::metadata(session, url).await?;
        let mut document = Document::new(text);
        document.metadata = metadata;
        Ok(document)
    }
}

/// Selenium Manager's cached driver: the newest version folder holding it.
fn cached_driver(name: &str, file: &str) -> Option<PathBuf> {
    let cache = std::env::var_os("SE_CACHE_PATH")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
                .map(|home| PathBuf::from(home).join(".cache").join("selenium"))
        })?;
    let mut found: Vec<PathBuf> = Vec::new();
    for platform in std::fs::read_dir(cache.join(name)).ok()?.filter_map(|e| e.ok()) {
        for version in
            std::fs::read_dir(platform.path()).into_iter().flatten().filter_map(|e| e.ok())
        {
            let path = version.path().join(file);
            if path.is_file() {
                found.push(path);
            }
        }
    }
    found.sort_by_key(|p| {
        p.parent()
            .and_then(|v| v.file_name())
            .map(|v| {
                v.to_string_lossy()
                    .split('.')
                    .map(|n| n.parse::<u64>().unwrap_or(0))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    });
    found.pop()
}

/// A WebDriver session and the driver it runs on.
struct Session {
    client: reqwest::Client,
    /// `http://127.0.0.1:{port}`.
    root: String,
    /// `{root}/session/{id}`.
    base: String,
    browser: SeleniumBrowser,
    driver: Child,
}

impl Session {
    /// Starts the driver and a session: `webdriver.Chrome(options, service)`.
    async fn start(loader: &SeleniumUrlLoader) -> Result<Self, Failure> {
        let (driver_path, browser_path) = loader.find_driver().await?;
        let capabilities =
            loader.capabilities(browser_path.as_deref().or(loader.binary_location.as_deref()))?;
        let port = free_port()?;
        let debug = std::env::var_os("SE_DEBUG").is_some_and(|v| !v.is_empty());
        let mut command = Command::new(&driver_path);
        match loader.browser {
            SeleniumBrowser::Chrome => {
                command.arg(format!("--port={port}"));
                if debug {
                    command.arg("--verbose");
                }
            }
            SeleniumBrowser::Firefox => {
                command.args(["--port", &port.to_string()]);
                if debug {
                    command.args(["--log", "debug"]);
                }
            }
        }
        let output = || if debug { Stdio::inherit() } else { Stdio::null() };
        let mut driver = command
            .stdin(Stdio::piped())
            .stdout(output())
            .stderr(output())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::PermissionDenied {
                    let name = driver_path.file_name().map(|n| n.to_string_lossy().into_owned());
                    Failure::WebDriver(WebDriverError::new(format!(
                        "'{}' executable may have wrong permissions.",
                        name.unwrap_or_default()
                    )))
                } else {
                    Failure::Other(Error::Config(format!(
                        "the driver {} could not be started: {e}",
                        driver_path.display()
                    )))
                }
            })?;
        let client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .map_err(|e| Error::Config(format!("the WebDriver client could not be built: {e}")))?;
        let root = format!("http://127.0.0.1:{port}");
        let deadline = tokio::time::Instant::now() + DRIVER_START;
        let mut count = 0_u32;
        loop {
            if let Ok(Some(status)) = driver.try_wait() {
                return Err(Failure::WebDriver(WebDriverError::new(format!(
                    "Service {} unexpectedly exited. Status code was: {}",
                    driver_path.display(),
                    status.code().unwrap_or(-1)
                ))));
            }
            if is_ready(&client, &root).await {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                let _ = driver.start_kill();
                return Err(Failure::WebDriver(WebDriverError::new(format!(
                    "Can not connect to the Service {}",
                    driver_path.display()
                ))));
            }
            tokio::time::sleep(Duration::from_secs_f64((0.01 + 0.05 * f64::from(count)).min(0.5)))
                .await;
            count += 1;
        }
        let body = json!({"capabilities": {"firstMatch": [{}], "alwaysMatch": capabilities}});
        let mut session = Self {
            client,
            base: String::new(),
            root: root.clone(),
            browser: loader.browser,
            driver,
        };
        match send(&session.client, "POST", &format!("{root}/session"), Some(body)).await {
            Ok(created) => {
                let id = created["sessionId"].as_str().unwrap_or_default();
                session.base = format!("{root}/session/{id}");
                Ok(session)
            }
            Err(error) => {
                session.stop().await;
                Err(error)
            }
        }
    }

    async fn command(
        &self,
        method: &str,
        path: &str,
        body: Option<Value>,
    ) -> Result<Value, Failure> {
        send(&self.client, method, &format!("{}/{path}", self.base), body).await
    }

    /// `find_element(by, value)`; `None` for `no such element`.
    async fn find(&self, using: &str, value: &str) -> Result<Option<String>, Failure> {
        match self.command("POST", "element", Some(json!({"using": using, "value": value}))).await {
            Ok(element) => Ok(element
                .as_object()
                .and_then(|o| o.values().next())
                .and_then(Value::as_str)
                .map(str::to_owned)),
            Err(Failure::WebDriver(error)) if error.code.as_deref() == Some("no such element") => {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// `get_attribute(name)` of a reflected attribute (`content`, `lang`):
    /// Selenium's atom reads the property, a string, so a missing attribute
    /// gives `""`.
    async fn attribute(&self, element: &str, name: &str) -> Result<Option<String>, Failure> {
        let value =
            self.command("GET", &format!("element/{element}/property/{name}"), None).await?;
        Ok(match value {
            Value::Null => None,
            Value::String(value) => Some(value),
            value => Some(value.to_string()),
        })
    }

    /// `driver.quit()`: ends the session, then the driver.
    async fn quit(mut self) {
        let _ = send(&self.client, "DELETE", &self.base, None).await;
        self.stop().await;
    }

    /// `Service.stop()`: `/shutdown` (not for geckodriver), then the process
    /// is ended.
    async fn stop(&mut self) {
        if matches!(self.driver.try_wait(), Ok(None)) && self.browser == SeleniumBrowser::Chrome {
            let shutdown = self
                .client
                .get(format!("{}/shutdown", self.root))
                .timeout(Duration::from_secs(10))
                .send()
                .await;
            if shutdown.is_ok() {
                for _ in 0..30 {
                    if !is_ready(&self.client, &self.root).await {
                        break;
                    }
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        }
        if matches!(self.driver.try_wait(), Ok(None)) {
            let _ = self.driver.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(60), self.driver.wait()).await;
        }
    }
}

/// A WebDriver error, Python's `WebDriverException` as Selenium's
/// `ErrorHandler.check_response` raises it.
#[derive(Debug)]
pub(crate) struct WebDriverError {
    /// The W3C error code, such as `no such element`, when the reply had one.
    code: Option<String>,
    /// `msg`.
    message: String,
    /// Whether the reply carried a screenshot (`screen`).
    screen: bool,
    /// `stacktrace`, its lines.
    stacktrace: Vec<String>,
}

impl WebDriverError {
    /// An error with a message alone.
    fn new(message: String) -> Self {
        Self { code: None, message, screen: false, stacktrace: Vec::new() }
    }

    /// The error of a reply with HTTP status 400 to 500, whose body is `body`.
    fn of_reply(body: &str) -> Self {
        let raw = body.trim();
        let mut value = match serde_json::from_str::<Value>(raw) {
            Ok(value @ Value::Object(_)) => value,
            _ => {
                return Self {
                    code: None,
                    message: raw.to_owned(),
                    screen: false,
                    stacktrace: Vec::new(),
                };
            }
        };
        if value.as_object().is_some_and(|o| o.len() == 1) {
            value = value["value"].take();
        }
        let Value::Object(value) = value else {
            return Self {
                code: None,
                message: python_str(&value),
                screen: false,
                stacktrace: Vec::new(),
            };
        };
        let code = value.get("error").and_then(Value::as_str).map(str::to_owned);
        let message = if code.is_some() {
            value.get("message").map_or_else(|| "None".to_owned(), python_str)
        } else {
            ["value", "message"]
                .iter()
                .filter_map(|k| value.get(*k))
                .find(|v| python_truthy(v))
                .map_or_else(|| "None".to_owned(), python_str)
        };
        let stacktrace = match value
            .get("stackTrace")
            .filter(|v| python_truthy(v))
            .or_else(|| value.get("stacktrace"))
        {
            Some(Value::String(trace)) if !trace.is_empty() => {
                trace.split('\n').map(str::to_owned).collect()
            }
            Some(Value::Array(frames)) => frames
                .iter()
                .map(|frame| {
                    let text = |k: &str| frame.get(k).map(python_str);
                    let mut file = text("fileName").unwrap_or_else(|| "<anonymous>".into());
                    if let Some(line) = frame.get("lineNumber").filter(|l| python_truthy(l)) {
                        file = format!("{file}:{}", python_str(line));
                    }
                    let mut method = text("methodName").unwrap_or_else(|| "<anonymous>".into());
                    if let Some(class) = text("className") {
                        method = format!("{class}.{method}");
                    }
                    format!("    at {method} ({file})")
                })
                .collect(),
            _ => Vec::new(),
        };
        Self { code, message, screen: value.get("screen").is_some_and(python_truthy), stacktrace }
    }
}

impl fmt::Display for WebDriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Message: {}", self.message)?;
        if self.screen {
            writeln!(f, "Screenshot: available via screen")?;
        }
        if !self.stacktrace.is_empty() {
            write!(f, "Stacktrace:\n{}", self.stacktrace.join("\n"))?;
        }
        Ok(())
    }
}

/// `str()` of a JSON value as Python prints it.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        value => value.to_string(),
    }
}

/// Whether Python reads the value as true.
fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|n| n != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Why loading a URL failed: an error of the driver, printed as Python's
/// `WebDriverException`, or another one.
#[derive(Debug)]
pub(crate) enum Failure {
    WebDriver(WebDriverError),
    Other(Error),
}

impl Failure {
    fn into_error(self) -> Error {
        match self {
            Self::WebDriver(error) => {
                Error::Transport { message: error.to_string(), retryable: false }
            }
            Self::Other(error) => error,
        }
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
            Self::WebDriver(error) => fmt::Display::fmt(error, f),
            Self::Other(Error::Transport { message, .. } | Error::Value(message)) => {
                f.write_str(message)
            }
            Self::Other(error) => fmt::Display::fmt(error, f),
        }
    }
}

/// A WebDriver command: its `value`, or the driver's error.
async fn send(
    client: &reqwest::Client,
    method: &str,
    url: &str,
    body: Option<Value>,
) -> Result<Value, Failure> {
    let method = reqwest::Method::from_bytes(method.as_bytes())
        .map_err(|_| Error::InvalidInput(format!("`{method}` is not an HTTP method")))?;
    let mut request = client
        .request(method, url)
        .header(reqwest::header::ACCEPT, "application/json")
        .header(reqwest::header::CONTENT_TYPE, "application/json;charset=UTF-8");
    if let Some(body) = body {
        request = request.body(body.to_string());
    }
    let response = request
        .send()
        .await
        .map_err(|e| Error::Transport { message: e.to_string(), retryable: false })?;
    let status = response.status().as_u16();
    let bytes = response
        .bytes()
        .await
        .map_err(|e| Error::Transport { message: e.to_string(), retryable: false })?;
    let body = String::from_utf8_lossy(&bytes);
    if (400..=500).contains(&status) {
        if status == 401 {
            return Err(Failure::WebDriver(WebDriverError {
                code: None,
                message: "Authorization Required".into(),
                screen: false,
                stacktrace: Vec::new(),
            }));
        }
        return Err(Failure::WebDriver(WebDriverError::of_reply(&body)));
    }
    let reply: Value = serde_json::from_str(body.trim())
        .map_err(|e| Error::Parse(format!("the driver's reply is not JSON: {e}")))?;
    Ok(reply.get("value").cloned().unwrap_or(Value::Null))
}

/// Whether the driver answers `/status` as ready, Selenium's
/// `utils.is_url_connectable`.
async fn is_ready(client: &reqwest::Client, root: &str) -> bool {
    let Ok(response) =
        client.get(format!("{root}/status")).timeout(Duration::from_secs(1)).send().await
    else {
        return false;
    };
    if response.status() != reqwest::StatusCode::OK {
        return false;
    }
    let Ok(data) = response.bytes().await.map(|b| serde_json::from_slice::<Value>(&b)) else {
        return false;
    };
    let Ok(data) = data else {
        return false;
    };
    let ready = match data.get("ready") {
        Some(Value::Null) | None => data.get("value").and_then(|v| v.get("ready")),
        ready => ready,
    };
    ready == Some(&Value::Bool(true))
}

/// A free local port, as Selenium's `utils.free_port`.
fn free_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| Error::Config(format!("no free port: {e}")))?;
    listener.local_addr().map(|a| a.port()).map_err(|e| Error::Config(format!("no free port: {e}")))
}

#[async_trait]
impl BaseLoader for SeleniumUrlLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let session = Session::start(self).await.map_err(Failure::into_error)?;
        let mut documents = Vec::new();
        for url in &self.urls {
            match self.load_url(&session, url).await {
                Ok(document) => documents.push(document),
                Err(error) if self.continue_on_failure => {
                    tracing::error!("Error fetching or processing {url}, exception: {error}");
                }
                Err(error) => {
                    session.quit().await;
                    return Err(error.into_error());
                }
            }
        }
        session.quit().await;
        Ok(documents)
    }
}
