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

/// The key of a W3C element reference.
const ELEMENT_KEY: &str = "element-6066-11e4-a52e-4f735466cecf";

/// Selenium 4.55's `getAttribute` atom (`selenium/getAttribute.js`).
const GET_ATTRIBUTE: &str = include_str!("selenium/getAttribute.js");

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
                // Selenium's Firefox `Service` asks for a WebDriver BiDi port.
                command.args(["--websocket-port", "0"]);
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
        // Selenium follows a redirect itself, with a GET.
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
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
            Ok(element) => Ok(element[ELEMENT_KEY].as_str().map(str::to_owned)),
            Err(Failure::WebDriver(error)) if error.is_no_such_element() => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// `element.get_attribute(name)`: Selenium's `getAttribute` atom run
    /// with `execute_script`.
    async fn attribute(&self, element: &str, name: &str) -> Result<Option<String>, Failure> {
        let script = format!("/* getAttribute */return ({GET_ATTRIBUTE}).apply(null, arguments);");
        let args = json!([{ELEMENT_KEY: element}, name]);
        let value = self
            .command("POST", "execute/sync", Some(json!({"script": script, "args": args})))
            .await?;
        Ok(match value {
            Value::Null => None,
            value => Some(python_str(&value)),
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

/// A WebDriver error: `str()` of the `WebDriverException` Selenium's
/// `ErrorHandler.check_response` raises, or of the Python error it runs
/// into on a reply it does not expect.
#[derive(Debug)]
pub(crate) struct WebDriverError {
    /// The name of the `ErrorCode` the status matched, such as
    /// `NO_SUCH_ELEMENT`.
    code: Option<&'static str>,
    text: String,
}

/// `selenium.common.exceptions.SUPPORT_MSG` and `ERROR_URL`.
const SUPPORT: &str = "For documentation on this error, please visit: \
    https://www.selenium.dev/documentation/webdriver/troubleshooting/errors";

/// A code of Selenium's `ErrorCode`.
#[derive(Debug, Clone, Copy)]
enum Code {
    Int(i64),
    Str(&'static str),
}

/// Selenium's `ErrorCode` in the order of `dir()`, which
/// `check_response` searches.
const ERROR_CODES: &[(&str, &[Code])] = {
    use Code::{Int, Str};
    &[
        ("DETACHED_SHADOW_ROOT", &[Int(65), Str("detached shadow root")]),
        ("ELEMENT_CLICK_INTERCEPTED", &[Int(64), Str("element click intercepted")]),
        ("ELEMENT_IS_NOT_SELECTABLE", &[Int(15), Str("element not selectable")]),
        ("ELEMENT_NOT_INTERACTABLE", &[Int(60), Str("element not interactable")]),
        ("ELEMENT_NOT_VISIBLE", &[Int(11), Str("element not visible")]),
        ("IME_ENGINE_ACTIVATION_FAILED", &[Int(31), Str("ime engine activation failed")]),
        ("IME_NOT_AVAILABLE", &[Int(30), Str("ime not available")]),
        ("INSECURE_CERTIFICATE", &[Str("insecure certificate")]),
        ("INVALID_ARGUMENT", &[Int(61), Str("invalid argument")]),
        ("INVALID_COOKIE_DOMAIN", &[Int(24), Str("invalid cookie domain")]),
        ("INVALID_COORDINATES", &[Str("invalid coordinates")]),
        ("INVALID_ELEMENT_COORDINATES", &[Int(29), Str("invalid element coordinates")]),
        ("INVALID_ELEMENT_STATE", &[Int(12), Str("invalid element state")]),
        ("INVALID_SELECTOR", &[Int(32), Str("invalid selector")]),
        ("INVALID_SESSION_ID", &[Str("invalid session id")]),
        ("INVALID_XPATH_SELECTOR", &[Int(51), Str("invalid selector")]),
        ("INVALID_XPATH_SELECTOR_RETURN_TYPER", &[Int(52), Str("invalid selector")]),
        ("JAVASCRIPT_ERROR", &[Int(17), Str("javascript error")]),
        ("METHOD_NOT_ALLOWED", &[Int(405), Str("unsupported operation")]),
        ("MOVE_TARGET_OUT_OF_BOUNDS", &[Int(34), Str("move target out of bounds")]),
        ("NO_ALERT_OPEN", &[Int(27), Str("no such alert")]),
        ("NO_SUCH_COOKIE", &[Int(62), Str("no such cookie")]),
        ("NO_SUCH_ELEMENT", &[Int(7), Str("no such element")]),
        ("NO_SUCH_FRAME", &[Int(8), Str("no such frame")]),
        ("NO_SUCH_SHADOW_ROOT", &[Str("no such shadow root")]),
        ("NO_SUCH_WINDOW", &[Int(23), Str("no such window")]),
        ("SCRIPT_TIMEOUT", &[Int(28), Str("script timeout")]),
        ("SESSION_NOT_CREATED", &[Int(33), Str("session not created")]),
        ("STALE_ELEMENT_REFERENCE", &[Int(10), Str("stale element reference")]),
        ("TIMEOUT", &[Int(21), Str("timeout")]),
        ("UNABLE_TO_CAPTURE_SCREEN", &[Int(63), Str("unable to capture screen")]),
        ("UNABLE_TO_SET_COOKIE", &[Int(25), Str("unable to set cookie")]),
        ("UNEXPECTED_ALERT_OPEN", &[Int(26), Str("unexpected alert open")]),
        ("UNKNOWN_COMMAND", &[Int(9), Str("unknown command")]),
        ("UNKNOWN_ERROR", &[Int(13), Str("unknown error")]),
        ("UNKNOWN_METHOD", &[Str("unknown method"), Str("unknown method exception")]),
        ("XPATH_LOOKUP_ERROR", &[Int(19), Str("invalid selector")]),
    ]
};

/// `ErrorCode.UNKNOWN_ERROR`, which some replies take as their status.
fn unknown_error() -> Value {
    json!([13, "unknown error"])
}

/// The `ErrorCode` whose codes hold `status`, by Python's `==`.
fn error_code(status: &Value) -> Option<&'static str> {
    let matches = |code: &Code| match (code, status) {
        (Code::Int(n), Value::Number(s)) => s.as_f64() == Some(*n as f64),
        (Code::Int(n), Value::Bool(b)) => i64::from(*b) == *n,
        (Code::Str(c), Value::String(s)) => s == c,
        _ => false,
    };
    ERROR_CODES.iter().find(|(_, codes)| codes.iter().any(matches)).map(|(name, _)| *name)
}

/// The URL fragment of the exceptions whose message points to Selenium's
/// documentation.
fn support_anchor(code: &str) -> Option<&'static str> {
    Some(match code {
        "NO_SUCH_ELEMENT" => "#nosuchelementexception",
        "STALE_ELEMENT_REFERENCE" => "#staleelementreferenceexception",
        "ELEMENT_NOT_VISIBLE" => "#elementnotvisibleexception",
        "ELEMENT_NOT_INTERACTABLE" => "#elementnotinteractableexception",
        "INVALID_SELECTOR" | "INVALID_XPATH_SELECTOR" | "INVALID_XPATH_SELECTOR_RETURN_TYPER" => {
            "#invalidselectorexception"
        }
        "ELEMENT_CLICK_INTERCEPTED" => "#elementclickinterceptedexception",
        "INVALID_SESSION_ID" => "#invalidsessionidexception",
        "SESSION_NOT_CREATED" => "#sessionnotcreatedexception",
        _ => return None,
    })
}

impl WebDriverError {
    /// `WebDriverException(message)`, its message already complete.
    fn new(message: String) -> Self {
        Self { code: None, text: format!("Message: {message}\n") }
    }

    /// A Python error other than a `WebDriverException`, by its `str()`.
    fn python(text: String) -> Self {
        Self { code: None, text }
    }

    /// `AttributeError` of `value.get(...)` on a value that is not a dict.
    fn no_get(value: &Value) -> Self {
        Self::python(format!("'{}' object has no attribute 'get'", python_type(value)))
    }

    /// The exception of the `ErrorCode` `code`, as raised with `msg`,
    /// `screen`, `stacktrace` and, for an alert, `alert_text`.
    fn raise(
        code: Option<&'static str>,
        msg: &Value,
        screen: &Value,
        stacktrace: Option<&[String]>,
        alert_text: &Value,
    ) -> Self {
        let mut msg = python_str(msg);
        if let Some(anchor) = code.and_then(support_anchor) {
            msg = format!("{msg}; {SUPPORT}{anchor}");
        }
        let mut text = format!("Message: {msg}\n");
        if python_truthy(screen) {
            text.push_str("Screenshot: available via screen\n");
        }
        if let Some(lines) = stacktrace.filter(|l| !l.is_empty()) {
            text.push_str("Stacktrace:\n");
            text.push_str(&lines.join("\n"));
        }
        if code == Some("UNEXPECTED_ALERT_OPEN") {
            text = format!("Alert Text: {}\n{text}", python_str(alert_text));
        }
        Self { code, text }
    }

    /// Whether Python raises `NoSuchElementException`.
    fn is_no_such_element(&self) -> bool {
        self.code == Some("NO_SUCH_ELEMENT")
    }
}

/// `ErrorHandler.check_response(response)` of Selenium 4.55.
fn check_response(response: &Map<String, Value>) -> Result<(), WebDriverError> {
    let mut status = response.get("status").cloned().unwrap_or(Value::Null);
    if !python_truthy(&status) {
        return Ok(());
    }
    let mut value = Value::Null;
    let mut message = response.get("message").cloned().unwrap_or_else(|| Value::from(""));
    let mut screen = response.get("screen").cloned().unwrap_or_else(|| Value::from(""));
    let is_int = matches!(&status, Value::Bool(_))
        || matches!(&status, Value::Number(n) if n.is_i64() || n.is_u64());
    // A reply that is not JSON is kept as it is (`ValueError`).
    if is_int
        && let Some(Value::String(json)) = response.get("value").filter(|v| python_truthy(v))
        && let Ok(parsed) = serde_json::from_str::<Value>(json)
    {
        value = parsed;
        if let Value::Object(map) = &value {
            if map.len() == 1 {
                value = map
                    .get("value")
                    .cloned()
                    .ok_or_else(|| WebDriverError::python("'value'".into()))?;
            }
            let Value::Object(map) = &value else {
                return Err(WebDriverError::no_get(&value));
            };
            status = map.get("error").cloned().unwrap_or(Value::Null);
            if python_truthy(&status) {
                message = map.get("message").cloned().unwrap_or(Value::Null);
            } else {
                status = map.get("status").cloned().unwrap_or_else(unknown_error);
                message = map
                    .get("value")
                    .filter(|v| python_truthy(v))
                    .or_else(|| map.get("message"))
                    .cloned()
                    .unwrap_or(Value::Null);
                if !message.is_string() {
                    value = message.clone();
                    message = match &message {
                        Value::Object(m) => m.get("message").cloned().unwrap_or(Value::Null),
                        _ => Value::Null,
                    };
                }
            }
        }
    }
    let code = error_code(&status);
    if !python_truthy(&value) {
        value = response.get("value").cloned().unwrap_or(Value::Null);
    }
    if value.is_string() {
        return Err(WebDriverError::raise(code, &value, &Value::Null, None, &Value::Null));
    }
    let mut stacktrace = None;
    if let Value::Object(map) = &value {
        if message == "" && map.contains_key("message") {
            message = map["message"].clone();
        }
        screen = map.get("screen").cloned().unwrap_or(Value::Null);
        let st_value = map
            .get("stackTrace")
            .filter(|v| python_truthy(v))
            .or_else(|| map.get("stacktrace"))
            .cloned()
            .unwrap_or(Value::Null);
        if python_truthy(&st_value) {
            stacktrace = Some(match &st_value {
                Value::String(trace) => trace.split('\n').map(str::to_owned).collect(),
                // Iterating a dict gives its keys, strings.
                Value::Object(_) => return Err(WebDriverError::no_get(&Value::from(""))),
                Value::Array(frames) => {
                    let mut lines = Vec::new();
                    for frame in frames {
                        let Value::Object(frame) = frame else {
                            return Err(WebDriverError::no_get(frame));
                        };
                        let line =
                            frame.get("lineNumber").cloned().unwrap_or_else(|| Value::from(""));
                        let mut file =
                            frame.get("fileName").map_or_else(|| "<anonymous>".into(), python_str);
                        if python_truthy(&line) {
                            file = format!("{file}:{}", python_str(&line));
                        }
                        let mut method = frame
                            .get("methodName")
                            .map_or_else(|| "<anonymous>".into(), python_str);
                        if let Some(class) = frame.get("className") {
                            method = format!("{}.{method}", python_str(class));
                        }
                        lines.push(format!("    at {method} ({file})"));
                    }
                    lines
                }
                // A number is not iterable (`TypeError`, caught).
                _ => Vec::new(),
            });
        }
    }
    let mut alert_text = Value::Null;
    if code == Some("UNEXPECTED_ALERT_OPEN")
        && let Value::Object(map) = &value
        && let Some(holder) = map.get("data").or_else(|| map.get("alert"))
    {
        let Value::Object(holder) = holder else {
            return Err(WebDriverError::no_get(holder));
        };
        alert_text = holder.get("text").cloned().unwrap_or(Value::Null);
    }
    Err(WebDriverError::raise(code, &message, &screen, stacktrace.as_deref(), &alert_text))
}

impl fmt::Display for WebDriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

/// The name of a JSON value's Python type.
fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_i64() || n.is_u64() => "int",
        Value::Number(_) => "float",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// `str()` of a JSON value as Python prints it.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        value => python_repr(value),
    }
}

/// `repr()` of a JSON value as Python prints it.
fn python_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => match n.as_f64() {
            Some(f) if !(n.is_i64() || n.is_u64()) => python_float(f),
            _ => n.to_string(),
        },
        Value::String(text) => python_str_repr(text),
        Value::Array(items) => {
            format!("[{}]", items.iter().map(python_repr).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", python_str_repr(k), python_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// `repr()` of a Python float.
fn python_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    // The shortest digits that give `f` back, and the decimal exponent.
    let scientific = format!("{f:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if negative { "-" } else { "" };
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        let text = if point <= 0 {
            format!("0.{}{digits}", "0".repeat(usize::try_from(-point).unwrap_or(0)))
        } else {
            let point = usize::try_from(point).unwrap_or(0);
            if digits.len() <= point {
                format!("{digits}{}.0", "0".repeat(point - digits.len()))
            } else {
                format!("{}.{}", &digits[..point], &digits[point..])
            }
        };
        return format!("{sign}{text}");
    }
    let mantissa =
        if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
    let exponent_sign = if exponent < 0 { '-' } else { '+' };
    format!("{sign}{mantissa}e{exponent_sign}{:02}", exponent.abs())
}

/// `repr()` of a Python string.
fn python_str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if !python_printable(c) => {
                let code = c as u32;
                if code < 0x100 {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code < 0x1_0000 {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Whether `str.isprintable()` holds for `c`: not a control, format,
/// separator (but the space), surrogate or private-use character.
fn python_printable(c: char) -> bool {
    let code = c as u32;
    !(c.is_control()
        || matches!(code, 0xa0 | 0xad | 0x1680 | 0x180e | 0x2000..=0x200f | 0x2028..=0x202f
            | 0x205f..=0x2064 | 0x2066..=0x206f | 0x3000 | 0xfeff | 0xfff9..=0xfffb
            | 0xe000..=0xf8ff | 0xf_0000..=0x10_ffff))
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

/// A WebDriver command: its `value`, or the driver's error, as Selenium's
/// `RemoteConnection._request` and `WebDriver.execute` give them.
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
    let status = response.status();
    let code = status.as_u16();
    if (300..304).contains(&code) {
        // Followed with a GET, as Selenium does.
        let location = response
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|l| l.to_str().ok())
            .map(str::to_owned)
            .ok_or_else(|| Error::Transport {
                message: format!("the driver redirected {url} nowhere"),
                retryable: false,
            })?;
        let location = reqwest::Url::parse(url)
            .and_then(|base| base.join(&location))
            .map_err(|e| Error::Transport { message: e.to_string(), retryable: false })?;
        return Box::pin(send(client, "GET", location.as_str(), None)).await;
    }
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|c| c.to_str().ok())
        .unwrap_or_default()
        .to_owned();
    let bytes = response
        .bytes()
        .await
        .map_err(|e| Error::Transport { message: e.to_string(), retryable: false })?;
    let data = String::from_utf8_lossy(&bytes);
    let reply: Map<String, Value> = if code == 401 {
        json!({"status": code, "value": "Authorization Required"})
            .as_object()
            .cloned()
            .unwrap_or_default()
    } else if code >= 400 {
        let value = if data.is_empty() {
            status.canonical_reason().unwrap_or_default().to_owned()
        } else {
            data.trim().to_owned()
        };
        json!({"status": code, "value": value}).as_object().cloned().unwrap_or_default()
    } else if content_type.split(';').any(|t| t.starts_with("image/png")) {
        json!({"status": 0, "value": data}).as_object().cloned().unwrap_or_default()
    } else {
        match serde_json::from_str::<Value>(data.trim()) {
            Err(_) => {
                let status =
                    if (200..300).contains(&code) { Value::from(0) } else { unknown_error() };
                json!({"status": status, "value": data.trim()})
                    .as_object()
                    .cloned()
                    .unwrap_or_default()
            }
            Ok(Value::Object(mut map)) => {
                // "Some drivers incorrectly return a response with no
                // 'value' field when they should return null."
                map.entry("value").or_insert(Value::Null);
                map
            }
            // `"value" not in data`, then `data["value"] = None`, then
            // `check_response(data)`.
            Ok(other) => {
                let text = match &other {
                    Value::Array(items) if items.iter().any(|i| i == "value") => {
                        "'list' object has no attribute 'get'".to_owned()
                    }
                    Value::Array(_) => {
                        "list indices must be integers or slices, not str".to_owned()
                    }
                    Value::String(s) if s.contains("value") => {
                        "'str' object has no attribute 'get'".to_owned()
                    }
                    Value::String(_) => "'str' object does not support item assignment".to_owned(),
                    // Python 3.14's text.
                    other => format!(
                        "argument of type '{}' is not a container or iterable",
                        python_type(other)
                    ),
                };
                return Err(Failure::WebDriver(WebDriverError::python(text)));
            }
        }
    };
    check_response(&reply).map_err(Failure::WebDriver)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Selenium's own `check_response` on the same replies.
    #[test]
    fn errors_read_as_selenium_s() {
        let reference: Value =
            serde_json::from_str(include_str!("../../tests/data/selenium_check_response.json"))
                .unwrap();
        for case in reference["cases"].as_array().unwrap() {
            let response = json!({"status": case["status"], "value": case["value"]});
            let got = check_response(response.as_object().unwrap()).err().map(|e| e.to_string());
            assert_eq!(got.as_deref(), case["python"].as_str(), "{}", case["value"]);
        }
    }

    #[test]
    fn python_reprs() {
        for (value, repr) in [
            (json!(1e20), "1e+20"),
            (json!(1.5e-5), "1.5e-05"),
            (json!(0.0001), "0.0001"),
            (json!(123_456_789_012_345_678.0), "1.2345678901234568e+17"),
            (json!(1.0), "1.0"),
            (json!(-2.5e16), "-2.5e+16"),
            (json!("it's"), "\"it's\""),
            (json!("a\"b'c"), "'a\"b\\'c'"),
            (json!("\u{7f}\u{85}\u{2028}"), "'\\x7f\\x85\\u2028'"),
        ] {
            assert_eq!(python_repr(&value), repr);
        }
    }
}
