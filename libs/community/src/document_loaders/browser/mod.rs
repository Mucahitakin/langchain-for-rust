//! A Chromium driven over the Chrome DevTools Protocol, doing what the
//! loaders built on Playwright need of it as Playwright does: launching,
//! contexts and pages, `page.goto` and its load states, `page.content()`,
//! locators and their visibility, and storage states. Selectors and storage
//! run Playwright's own page scripts (`playwright/`).
//!
//! Each loader uses part of it, so with only some of them built the rest is
//! unused.
#![cfg_attr(
    not(all(feature = "playwright", feature = "chromium", feature = "browserbase")),
    allow(dead_code)
)]

mod cdp;
mod launch;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use serde_json::{Value, json};
use tokio::sync::{Mutex, watch};
use tokio::task::JoinHandle;

pub(crate) use cdp::Tls;
use cdp::{Connection, Event};
pub use launch::BrowserProxy;
pub(crate) use launch::LaunchOptions;
use launch::{Launched, launch};

/// `USER_AGENT`, else `DefaultLangchainUserAgent` with a warning, as
/// `langchain_community.utils.user_agent.get_user_agent` gives.
pub(crate) fn get_user_agent() -> String {
    match std::env::var("USER_AGENT") {
        Ok(agent) if !agent.is_empty() => agent,
        _ => {
            tracing::warn!(
                "USER_AGENT environment variable not set, consider setting it to identify your \
                 requests."
            );
            "DefaultLangchainUserAgent".to_owned()
        }
    }
}

/// An error of the browser, with the text Playwright gives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BrowserError {
    message: String,
    /// The call log gathered so far.
    log: Vec<String>,
    /// Whether Playwright gives up on it at once instead of trying again: a
    /// JavaScript error or a bad selector (`isNonRetriableError`).
    final_: bool,
}

impl BrowserError {
    pub(crate) fn new(message: String) -> Self {
        Self { message, log: Vec::new(), final_: false }
    }

    /// An error Playwright does not retry.
    fn non_retriable(message: String) -> Self {
        Self { final_: true, ..Self::new(message) }
    }

    fn closed() -> Self {
        Self::new("Target page, context or browser has been closed".into())
    }

    /// The error with `log` as its call log.
    fn with_log(mut self, log: Vec<String>) -> Self {
        self.log = log;
        self
    }

    /// The message as `str()` of Playwright's error for the call `api`, with
    /// its call log; a line's leading spaces go before its dash, as
    /// Playwright prints them.
    pub(crate) fn of_call(self, api: &str, log: &[String]) -> Self {
        let mut message = format!("{api}: {}", self.message);
        let lines: Vec<&String> = self.log.iter().chain(log).collect();
        if !lines.is_empty() {
            message.push_str("\nCall log:\n");
            for line in lines {
                let text = line.trim_start_matches(' ');
                message.push_str("  ");
                message.push_str(&line[..line.len() - text.len()]);
                message.push_str("- ");
                message.push_str(text);
                message.push('\n');
            }
        }
        Self::new(message)
    }
}

impl fmt::Display for BrowserError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl From<BrowserError> for langchain_core::Error {
    fn from(error: BrowserError) -> Self {
        Self::Transport { message: error.message, retryable: false }
    }
}

/// The load states of Playwright: `LifecycleEvent`.
const LOAD_STATES: [&str; 4] = ["load", "domcontentloaded", "networkidle", "commit"];

/// `verifyLifecycle` of Playwright: `networkidle0` is `networkidle`.
fn verify_load_state(name: &str, state: &str) -> Result<&'static str, BrowserError> {
    let state = if state == "networkidle0" { "networkidle" } else { state };
    LOAD_STATES.iter().copied().find(|s| *s == state).ok_or_else(|| {
        BrowserError::new(format!(
            "{name}: expected one of (load|domcontentloaded|networkidle|commit)"
        ))
    })
}

/// `helper.completeUserURL` of Playwright.
fn complete_user_url(url: &str) -> String {
    if url.starts_with("localhost") || url.starts_with("127.0.0.1") {
        format!("http://{url}")
    } else {
        url.to_owned()
    }
}

/// A running or connected Chromium.
pub struct Browser {
    conn: Arc<Connection>,
    launched: Mutex<Option<Launched>>,
}

impl fmt::Debug for Browser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Browser").finish_non_exhaustive()
    }
}

/// What a context is created with.
#[derive(Debug, Clone, Default)]
pub(crate) struct ContextOptions {
    /// `user_agent`.
    pub user_agent: Option<String>,
    /// `storage_state`, read from its file.
    pub storage_state: Option<Value>,
    /// The proxy's credentials, answered to its authentication requests.
    pub credentials: Option<(String, String)>,
}

/// A browser context: its own cookies and storage.
pub(crate) struct BrowserContext {
    conn: Arc<Connection>,
    /// `None` for the browser's default context.
    id: Option<String>,
    options: ContextOptions,
    /// Whether pages get Playwright's default 1280x720 viewport (not in the
    /// default context of a connected browser).
    viewport: bool,
}

impl Browser {
    /// Launches Chromium, as `chromium.launch(headless=..., proxy=...)`.
    pub(crate) async fn launch(options: &LaunchOptions) -> Result<Self, BrowserError> {
        let launched = launch(options).await?;
        let conn = match Connection::connect(&launched.ws_url, None).await {
            Ok(conn) => conn,
            Err(error) => {
                launched.shut_down().await;
                return Err(error);
            }
        };
        Ok(Self { conn: Arc::new(conn), launched: Mutex::new(Some(launched)) })
    }

    /// Connects to a running browser, as `chromium.connect_over_cdp`.
    pub(crate) async fn connect_over_cdp(
        ws_url: &str,
        tls: Option<&Tls>,
    ) -> Result<Self, BrowserError> {
        let conn = Connection::connect(ws_url, tls).await?;
        Ok(Self { conn: Arc::new(conn), launched: Mutex::new(None) })
    }

    /// The browser's version, such as `Chrome/134.0.6998.35`.
    pub async fn version(&self) -> langchain_core::Result<String> {
        let version = self.conn.call(None, "Browser.getVersion", json!({})).await?;
        Ok(version["product"].as_str().unwrap_or_default().to_owned())
    }

    /// A new context, as `browser.new_context(...)`.
    pub(crate) async fn new_context(
        &self,
        options: ContextOptions,
    ) -> Result<BrowserContext, BrowserError> {
        let created = self
            .conn
            .call(None, "Target.createBrowserContext", json!({"disposeOnDetach": true}))
            .await?;
        let id = created["browserContextId"].as_str().map(str::to_owned);
        let context = BrowserContext { conn: Arc::clone(&self.conn), id, options, viewport: true };
        if let Some(state) = context.options.storage_state.clone() {
            context.set_storage_state(&state).await?;
        }
        Ok(context)
    }

    /// The first page of the default context of a connected browser, as
    /// `browser.contexts[0].pages[0]`.
    pub(crate) async fn first_page(&self) -> Result<Page, BrowserError> {
        let targets = self.conn.call(None, "Target.getTargets", json!({})).await?;
        let target = targets["targetInfos"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|t| t["type"] == "page")
            .and_then(|t| t["targetId"].as_str())
            .ok_or_else(|| BrowserError::new("list index out of range".into()))?
            .to_owned();
        let context = BrowserContext {
            conn: Arc::clone(&self.conn),
            id: None,
            options: ContextOptions::default(),
            viewport: false,
        };
        Page::attach(&context, target, false).await
    }

    /// Closes the browser, as `browser.close()`: a launched one ends, a
    /// connected one is only disconnected from.
    pub(crate) async fn close(&self) {
        let launched = self.launched.lock().await.take();
        if launched.is_some() {
            let _ = tokio::time::timeout(
                Duration::from_secs(5),
                self.conn.call(None, "Browser.close", json!({})),
            )
            .await;
        }
        self.conn.disconnect().await;
        if let Some(launched) = launched {
            launched.shut_down().await;
        }
    }
}

impl BrowserContext {
    /// A new page, as `context.new_page()`.
    pub(crate) async fn new_page(&self) -> Result<Page, BrowserError> {
        let mut params = json!({"url": "about:blank"});
        if let Some(id) = &self.id {
            params["browserContextId"] = Value::from(id.as_str());
        }
        let created = self.conn.call(None, "Target.createTarget", params).await?;
        let target = created["targetId"].as_str().unwrap_or_default().to_owned();
        Page::attach(self, target, true).await
    }

    /// Closes the context and its pages.
    pub(crate) async fn close(&self) {
        if let Some(id) = &self.id {
            let _ = self
                .conn
                .call(None, "Target.disposeBrowserContext", json!({"browserContextId": id}))
                .await;
        }
    }

    /// `storage_state`, as Playwright's `setStorageState`: its cookies, then
    /// each origin, on a page of the origin whose requests are answered with
    /// an empty document, restored by Playwright's `StorageScript`
    /// (`localStorage`, IndexedDB, OPFS).
    async fn set_storage_state(&self, state: &Value) -> Result<(), BrowserError> {
        self.restore_storage_state(state).await.map_err(|e| {
            BrowserError::new(format!("Error setting storage state:\n{}", e.message))
                .with_log(e.log)
        })
    }

    async fn restore_storage_state(&self, state: &Value) -> Result<(), BrowserError> {
        let cookies: Vec<Value> = state["cookies"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|cookie| {
                let mut cookie = cookie.as_object().cloned().unwrap_or_default();
                if cookie.get("expires").and_then(Value::as_f64) == Some(-1.0) {
                    cookie.remove("expires");
                }
                Value::Object(cookie)
            })
            .collect();
        if !cookies.is_empty() {
            let mut params = json!({"cookies": cookies});
            if let Some(id) = &self.id {
                params["browserContextId"] = Value::from(id.as_str());
            }
            self.conn.call(None, "Storage.setCookies", params).await?;
        }
        // As a `Map` of the origins: the last entry of an origin wins, in the
        // order of first appearance.
        let mut origins: Vec<(String, Value)> = Vec::new();
        for origin in state["origins"].as_array().into_iter().flatten() {
            let name = origin["origin"].as_str().unwrap_or_default().to_owned();
            match origins.iter_mut().find(|(n, _)| *n == name) {
                Some(entry) => entry.1 = origin.clone(),
                None => origins.push((name, origin.clone())),
            }
        }
        if origins.is_empty() {
            return Ok(());
        }
        let page = self.new_page().await?;
        let result = async {
            page.fulfill_all().await?;
            for (origin, origin_state) in &origins {
                page.goto_impl(origin, "load", None).await?;
                let restore = format!(
                    "(() => {{\n            const module = {{}};\n            {STORAGE_SCRIPT}\n            \
                     const script = new (module.exports.StorageScript())(\"chromium\");\n            \
                     return script.restore({origin_state});\n          }})()"
                );
                page.evaluate_utility(&restore).await?;
            }
            Ok(())
        }
        .await;
        page.close().await;
        result
    }
}

/// The response of a navigation, Playwright's `Response`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageResponse {
    /// The URL of the response, after redirects.
    pub url: String,
    /// The HTTP status.
    pub status: u16,
    /// The HTTP status text.
    pub status_text: String,
    /// The headers, with lower-case names.
    pub headers: BTreeMap<String, String>,
}

/// What the events of a page tell.
#[derive(Debug, Default)]
struct PageState {
    frame_id: String,
    /// The document committed last.
    loader: Option<String>,
    url: String,
    /// The load states fired, per document.
    fired: HashMap<String, HashSet<&'static str>>,
    responses: HashMap<String, PageResponse>,
    failures: HashMap<String, String>,
    same_document: u64,
    /// The page's own JavaScript context of the main frame.
    main_context: Option<i64>,
    crashed: bool,
    closed: bool,
}

/// A JavaScript world of a document: the page's own, or Playwright's
/// utility world, which the page's scripts do not see.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum World {
    Main,
    Utility,
}

/// The utility world and Playwright's injected script in each world, for
/// the document `loader`.
#[derive(Debug, Default)]
struct Worlds {
    loader: Option<String>,
    utility: Option<Value>,
    scripts: HashMap<World, String>,
}

/// A browser tab.
pub struct Page {
    conn: Arc<Connection>,
    session: String,
    target: String,
    state: watch::Receiver<PageState>,
    tracker: JoinHandle<()>,
    fulfill: Arc<std::sync::atomic::AtomicBool>,
    worlds: Mutex<Worlds>,
}

impl fmt::Debug for Page {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Page").field("url", &self.url()).finish_non_exhaustive()
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        self.tracker.abort();
    }
}

impl Page {
    async fn attach(
        context: &BrowserContext,
        target: String,
        fresh: bool,
    ) -> Result<Self, BrowserError> {
        let conn = Arc::clone(&context.conn);
        let attached = conn
            .call(None, "Target.attachToTarget", json!({"targetId": target, "flatten": true}))
            .await?;
        let session = attached["sessionId"].as_str().unwrap_or_default().to_owned();
        let events = conn.subscribe(Some(&session));
        let closing = conn.subscribe(None);
        let s = Some(session.as_str());
        conn.call(s, "Page.enable", json!({})).await?;
        let tree = conn.call(s, "Page.getFrameTree", json!({})).await?;
        let frame = &tree["frameTree"]["frame"];
        let mut initial = PageState {
            frame_id: frame["id"].as_str().unwrap_or_default().to_owned(),
            url: frame["url"].as_str().unwrap_or_default().to_owned(),
            ..PageState::default()
        };
        if let Some(loader) = frame["loaderId"].as_str() {
            initial.loader = Some(loader.to_owned());
            // The first document of a new tab has loaded.
            if fresh {
                initial.fired.insert(loader.to_owned(), LOAD_STATES.into_iter().collect());
            }
        }
        conn.call(s, "Page.setLifecycleEventsEnabled", json!({"enabled": true})).await?;
        conn.call(s, "Runtime.enable", json!({})).await?;
        conn.call(s, "Network.enable", json!({})).await?;
        if context.viewport {
            conn.call(s, "Emulation.setFocusEmulationEnabled", json!({"enabled": true})).await?;
            conn.call(
                s,
                "Emulation.setDeviceMetricsOverride",
                json!({
                    "mobile": false, "width": 1280, "height": 720,
                    "screenWidth": 1280, "screenHeight": 720, "deviceScaleFactor": 1,
                    "screenOrientation": {"angle": 0, "type": "landscapePrimary"},
                }),
            )
            .await?;
        }
        if let Some(agent) = &context.options.user_agent {
            conn.call(s, "Emulation.setUserAgentOverride", json!({"userAgent": agent})).await?;
        }
        let (sender, state) = watch::channel(initial);
        let fulfill = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let tracker = tokio::spawn(track(
            Arc::clone(&conn),
            session.clone(),
            target.clone(),
            events,
            closing,
            sender,
            context.options.credentials.clone(),
            Arc::clone(&fulfill),
        ));
        let page =
            Self { conn, session, target, state, tracker, fulfill, worlds: Mutex::default() };
        if context.options.credentials.is_some() {
            page.call(
                "Fetch.enable",
                json!({"handleAuthRequests": true, "patterns": [{"urlPattern": "*"}]}),
            )
            .await?;
        }
        Ok(page)
    }

    async fn call(&self, method: &str, params: Value) -> Result<Value, BrowserError> {
        self.conn.call(Some(&self.session), method, params).await
    }

    /// Answers every request of the page with an empty document.
    async fn fulfill_all(&self) -> Result<(), BrowserError> {
        self.fulfill.store(true, std::sync::atomic::Ordering::SeqCst);
        self.call("Fetch.enable", json!({"patterns": [{"urlPattern": "*"}]})).await?;
        Ok(())
    }

    /// The URL of the page.
    pub fn url(&self) -> String {
        self.state.borrow().url.clone()
    }

    /// `page.goto(url, wait_until=..., timeout=...)`: the response of the
    /// document, `None` for a navigation within the document. `timeout`
    /// `None` waits without limit. Errors read as Playwright's.
    pub(crate) async fn goto(
        &self,
        url: &str,
        wait_until: &str,
        timeout: Option<Duration>,
    ) -> Result<Option<PageResponse>, BrowserError> {
        // Python checks it before the call, so its message has no prefix.
        let wait_until = verify_load_state("wait_until", wait_until)?;
        self.goto_impl(url, wait_until, timeout).await.map_err(|e| e.of_call("Page.goto", &[]))
    }

    /// `frame.gotoImpl`: the navigation, its errors carrying the call log.
    async fn goto_impl(
        &self,
        url: &str,
        wait_until: &'static str,
        timeout: Option<Duration>,
    ) -> Result<Option<PageResponse>, BrowserError> {
        let url = complete_user_url(url);
        let log = vec![format!("navigating to \"{url}\", waiting until \"{wait_until}\"")];
        let navigating = self.navigate(&url, wait_until);
        let result = match timeout {
            None => navigating.await,
            Some(limit) => tokio::time::timeout(limit, navigating).await.unwrap_or_else(|_| {
                Err(BrowserError::new(format!("Timeout {}ms exceeded.", limit.as_millis())))
            }),
        };
        result.map_err(|e| e.with_log(log))
    }

    async fn navigate(
        &self,
        url: &str,
        wait_until: &'static str,
    ) -> Result<Option<PageResponse>, BrowserError> {
        let mut state = self.state.clone();
        let (frame_id, same_document) = {
            let s = state.borrow_and_update();
            (s.frame_id.clone(), s.same_document)
        };
        let result = self.call("Page.navigate", json!({"url": url, "frameId": frame_id})).await?;
        if let Some(error) = result["errorText"].as_str().filter(|e| !e.is_empty()) {
            return Err(BrowserError::new(format!("{error} at {url}")));
        }
        let Some(loader) = result["loaderId"].as_str().map(str::to_owned) else {
            // A navigation within the document.
            wait_for(&mut state, |s| (s.same_document > same_document).then_some(Ok(()))).await?;
            wait_for(&mut state, |s| {
                let loader = s.loader.as_deref()?;
                s.fired.get(loader)?.contains(wait_until).then_some(Ok(()))
            })
            .await?;
            return Ok(None);
        };
        wait_for(&mut state, |s| {
            if s.crashed {
                return Some(Err(BrowserError::new(
                    "Navigation failed because page crashed!".into(),
                )));
            }
            if let Some(error) = s.failures.get(&loader) {
                return Some(Err(BrowserError::new(format!("{error} at {url}"))));
            }
            s.fired.get(&loader)?.contains(wait_until).then_some(Ok(()))
        })
        .await?;
        Ok(self.state.borrow().responses.get(&loader).cloned())
    }

    /// `page.wait_for_load_state(state, timeout=...)`.
    pub(crate) async fn wait_for_load_state(
        &self,
        state: &str,
        timeout: Option<Duration>,
    ) -> Result<(), BrowserError> {
        let wanted = verify_load_state("state", state)
            .map_err(|e| e.of_call("Page.wait_for_load_state", &[]))?;
        let mut receiver = self.state.clone();
        let waiting = wait_for(&mut receiver, |s| {
            let loader = s.loader.as_deref()?;
            s.fired.get(loader)?.contains(wanted).then_some(Ok(()))
        });
        let result = match timeout {
            None => waiting.await,
            Some(limit) => tokio::time::timeout(limit, waiting).await.unwrap_or_else(|_| {
                Err(BrowserError::new(format!("Timeout {}ms exceeded.", limit.as_millis())))
            }),
        };
        result.map_err(|e| e.of_call("Page.wait_for_load_state", &[]))
    }

    /// The worlds of the current document, cleared when the document has
    /// changed.
    async fn worlds(&self) -> tokio::sync::MutexGuard<'_, Worlds> {
        let loader = self.state.borrow().loader.clone();
        let mut worlds = self.worlds.lock().await;
        if worlds.loader != loader {
            *worlds = Worlds { loader, ..Worlds::default() };
        }
        worlds
    }

    /// The context of the utility world of the current document.
    async fn utility_context(&self, worlds: &mut Worlds) -> Result<Value, BrowserError> {
        if let Some(context) = &worlds.utility {
            return Ok(context.clone());
        }
        let frame_id = self.state.borrow().frame_id.clone();
        let world = self
            .call(
                "Page.createIsolatedWorld",
                json!({
                    "frameId": frame_id,
                    "worldName": "__playwright_utility_world__",
                    "grantUniveralAccess": true,
                }),
            )
            .await?;
        let context = world["executionContextId"].clone();
        worlds.utility = Some(context.clone());
        Ok(context)
    }

    /// Forgets the worlds after an error that says their document is gone.
    async fn forget_worlds_on(&self, error: &BrowserError) {
        const GONE: [&str; 5] = [
            "Cannot find context with specified id",
            "Could not find object with given id",
            "Execution context was destroyed",
            "Cannot find default execution context",
            "Inspected target navigated or closed",
        ];
        if GONE.iter().any(|g| error.message.contains(g)) {
            *self.worlds.lock().await = Worlds::default();
        }
    }

    /// Evaluates `expression` in Playwright's utility world, returning its
    /// JSON value.
    async fn evaluate_utility(&self, expression: &str) -> Result<Value, BrowserError> {
        let context = {
            let mut worlds = self.worlds().await;
            self.utility_context(&mut worlds).await?
        };
        let result = self
            .run(json!({
                "expression": expression,
                "contextId": context,
                "returnByValue": true,
                "awaitPromise": true,
            }))
            .await;
        if let Err(error) = &result {
            self.forget_worlds_on(error).await;
        }
        result
    }

    /// Playwright's injected script in `world`, with the selector helpers:
    /// the object id of `{injected, selectors}`.
    async fn injected_script(&self, world: World) -> Result<String, BrowserError> {
        let mut worlds = self.worlds().await;
        if let Some(script) = worlds.scripts.get(&world) {
            return Ok(script.clone());
        }
        let options = json!({
            "isUnderTest": false, "sdkLanguage": "python", "frameSeq": 0,
            "testIdAttributeName": "data-testid", "stableRafCount": 1, "browserName": "chromium",
            "shouldPrependErrorPrefix": false, "isUtilityWorld": world == World::Utility,
            "customEngines": [],
        });
        // As Playwright's `FrameExecutionContext.injectedScript`.
        let expression = format!(
            "\n        (() => {{\n        \n        const module = {{}};\n        {INJECTED_SCRIPT}\n        \
             const injected = new (module.exports.InjectedScript())(globalThis, {options});\n        \
             {SELECTORS_SCRIPT}\n        return {{ injected, selectors: __langchainSelectors }};\n        }})();\n      "
        );
        let mut params = json!({"expression": expression});
        match world {
            World::Utility => params["contextId"] = self.utility_context(&mut worlds).await?,
            World::Main => {
                if let Some(context) = self.state.borrow().main_context {
                    params["contextId"] = Value::from(context);
                }
            }
        }
        let reply = self.call("Runtime.evaluate", params).await?;
        if let Some(details) = reply.get("exceptionDetails") {
            return Err(BrowserError::non_retriable(exception_message(details)));
        }
        let id = reply["result"]["objectId"]
            .as_str()
            .ok_or_else(|| BrowserError::new("the injected script gave no object".into()))?
            .to_owned();
        worlds.scripts.insert(world, id.clone());
        Ok(id)
    }

    /// Calls `function` with `this` the injected script of `world` and
    /// `args`: its JSON value, or with `by_value` false its object id
    /// (`null` for `null` or `undefined`).
    async fn call_injected(
        &self,
        world: World,
        function: &str,
        args: Vec<Value>,
        by_value: bool,
    ) -> Result<Value, BrowserError> {
        let script = self.injected_script(world).await?;
        let arguments: Vec<Value> = args.into_iter().map(|value| json!({"value": value})).collect();
        let reply = self
            .call(
                "Runtime.callFunctionOn",
                json!({
                    "functionDeclaration": function,
                    "objectId": script,
                    "arguments": arguments,
                    "returnByValue": by_value,
                    "awaitPromise": true,
                }),
            )
            .await;
        let reply = match reply {
            Ok(reply) => reply,
            Err(error) => {
                self.forget_worlds_on(&error).await;
                return Err(error);
            }
        };
        if let Some(details) = reply.get("exceptionDetails") {
            return Err(BrowserError::non_retriable(exception_message(details)));
        }
        let result = &reply["result"];
        Ok(if by_value {
            result["value"].clone()
        } else {
            result.get("objectId").cloned().unwrap_or(Value::Null)
        })
    }

    /// The selector as the server resolves it for the main frame: the
    /// `info` (`{parsed, world, strict}`) its queries take, and their world.
    async fn resolve_selector(
        &self,
        selector: &str,
        strict: bool,
    ) -> Result<(Value, World), BrowserError> {
        let resolved = self
            .call_injected(
                World::Utility,
                "function(selector, strict) { return this.selectors.resolve(selector, strict); }",
                vec![Value::from(selector), Value::from(strict)],
                true,
            )
            .await?;
        if let Some(error) = resolved["error"].as_str() {
            return Err(BrowserError::non_retriable(error.to_owned()));
        }
        if resolved["frames"] == true {
            return Err(BrowserError::non_retriable(format!(
                "selectors that enter frames are not supported: {selector}"
            )));
        }
        let info = resolved["info"].clone();
        let world = if info["world"] == "main" { World::Main } else { World::Utility };
        Ok((info, world))
    }

    /// `asLocator("python", selector)`, as Playwright's call logs show a
    /// selector.
    async fn as_locator(&self, selector: &str) -> String {
        self.call_injected(
            World::Utility,
            "function(selector) { return this.selectors.asLocator(selector); }",
            vec![Value::from(selector)],
            true,
        )
        .await
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| selector.to_owned())
    }

    /// Runs `body`, the end of a function of `info` that has the
    /// `injected` script and the `elements` the selector matches, as the
    /// server's `callOnSelector` does.
    async fn call_on_selector(
        &self,
        selector: &str,
        strict: bool,
        body: &str,
        by_value: bool,
    ) -> Result<Value, BrowserError> {
        let (info, world) = self.resolve_selector(selector, strict).await?;
        let function = format!(
            "function(info) {{ const injected = this.injected; \
             const elements = injected.querySelectorAll(info.parsed, document); {body} }}"
        );
        self.call_injected(world, &function, vec![info], by_value).await
    }

    /// `frame.queryCount(selector)`.
    async fn query_count(&self, selector: &str) -> Result<u64, BrowserError> {
        let count = self
            .call_on_selector(
                selector,
                false,
                "injected.checkDeprecatedSelectorUsage(info.parsed, elements); return elements.length;",
                true,
            )
            .await?;
        Ok(count.as_u64().unwrap_or(0))
    }

    /// `locator.is_visible()` of the strict locator `selector`.
    async fn is_visible(&self, selector: &str) -> Result<bool, BrowserError> {
        let visible = self
            .call_on_selector(
                selector,
                true,
                "injected.checkDeprecatedSelectorUsage(info.parsed, elements); \
                 if (info.strict && elements.length > 1) \
                   throw injected.strictModeViolationError(info.parsed, elements); \
                 if (!elements.length) return false; \
                 return injected.elementState(elements[0], 'visible', true).matches;",
                true,
            )
            .await;
        match visible {
            Ok(visible) => Ok(visible == true),
            // `isVisibleInternal`: only errors that are not retried count.
            Err(error) if error.final_ => {
                let log = format!("  checking visibility of {}", self.as_locator(selector).await);
                Err(error.of_call("Locator.is_visible", &[log]))
            }
            Err(_) => Ok(false),
        }
    }

    /// Runs `attempt` until it gives a value, as Playwright's
    /// `retryWithProgressAndBackoff`, within `timeout`; errors that are not
    /// final are tried again.
    async fn retry<T, F, Fut>(&self, timeout: Duration, mut attempt: F) -> Result<T, BrowserError>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<Option<T>, BrowserError>>,
    {
        let limit = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        let mut backoff: Vec<u64> = vec![20, 50, 100, 100, 500];
        while backoff.last().is_some_and(|last| *last > limit / 5) {
            backoff.pop();
        }
        backoff.insert(0, 0);
        let polling = async {
            let mut index = 0;
            loop {
                let wait = backoff[index.min(backoff.len() - 1)];
                index += 1;
                if wait > 0 {
                    tokio::time::sleep(Duration::from_millis(wait)).await;
                }
                if self.state.borrow().closed {
                    return Err(BrowserError::closed());
                }
                match attempt().await {
                    Ok(Some(value)) => return Ok(value),
                    Err(error) if error.final_ => return Err(error),
                    Ok(None) | Err(_) => {}
                }
            }
        };
        tokio::time::timeout(timeout, polling).await.unwrap_or_else(|_| {
            Err(BrowserError::new(format!("Timeout {}ms exceeded.", timeout.as_millis())))
        })
    }

    /// `locator.evaluate(expression)` of the strict locator `selector`:
    /// waits for its element, as `frame.wait_for_selector(state="attached")`,
    /// then calls the function `expression` with it in the page's world.
    async fn evaluate_on_selector(
        &self,
        selector: &str,
        expression: &str,
    ) -> Result<Value, BrowserError> {
        const TIMEOUT: Duration = Duration::from_secs(30);
        let log = vec![format!("waiting for {}", self.as_locator(selector).await)];
        let found = self
            .retry(TIMEOUT, || async {
                let element = self
                    .call_on_selector(
                        selector,
                        true,
                        "injected.checkDeprecatedSelectorUsage(info.parsed, elements); \
                         if (info.strict && elements.length > 1) \
                           throw injected.strictModeViolationError(info.parsed, elements); \
                         return elements.length ? elements[0] : null;",
                        false,
                    )
                    .await?;
                let Some(element) = element.as_str() else { return Ok(None) };
                // The element in the page's own world; a failure is retried.
                let adopted = self.adopt(element).await;
                let _ = self.call("Runtime.releaseObject", json!({"objectId": element})).await;
                Ok(adopted.ok())
            })
            .await;
        let element =
            found.map_err(|e| e.with_log(log.clone()).of_call("Locator.evaluate", &[]))?;
        let reply = self
            .call(
                "Runtime.callFunctionOn",
                json!({
                    "functionDeclaration": expression,
                    "objectId": element,
                    "arguments": [{"objectId": element}],
                    "returnByValue": true,
                    "awaitPromise": true,
                }),
            )
            .await;
        let _ = self.call("Runtime.releaseObject", json!({"objectId": element})).await;
        let reply = reply.map_err(|e| e.with_log(log.clone()).of_call("Locator.evaluate", &[]))?;
        if let Some(details) = reply.get("exceptionDetails") {
            return Err(BrowserError::new(exception_message(details))
                .with_log(log)
                .of_call("Locator.evaluate", &[]));
        }
        Ok(reply["result"]["value"].clone())
    }

    /// The element `object_id` of the utility world in the page's own world,
    /// as Playwright's `adoptElementHandle`.
    async fn adopt(&self, object_id: &str) -> Result<String, BrowserError> {
        let node = self.call("DOM.describeNode", json!({"objectId": object_id})).await?;
        let mut params = json!({"backendNodeId": node["node"]["backendNodeId"]});
        if let Some(context) = self.state.borrow().main_context {
            params["executionContextId"] = Value::from(context);
        }
        let resolved = self.call("DOM.resolveNode", params).await?;
        resolved["object"]["objectId"]
            .as_str()
            .filter(|_| resolved["object"]["subtype"] != "null")
            .map(str::to_owned)
            .ok_or_else(|| {
                BrowserError::new("Unable to adopt element handle from a different document".into())
            })
    }

    async fn evaluate_value(&self, expression: &str) -> Result<Value, BrowserError> {
        self.run(json!({"expression": expression, "returnByValue": true, "awaitPromise": true}))
            .await
    }

    async fn run(&self, params: Value) -> Result<Value, BrowserError> {
        let reply = self.call("Runtime.evaluate", params).await?;
        if let Some(details) = reply.get("exceptionDetails") {
            return Err(BrowserError::non_retriable(exception_message(details)));
        }
        Ok(reply["result"]["value"].clone())
    }

    /// The JSON value of a JavaScript expression in the page, as
    /// `page.evaluate`: a function is called without arguments, and a
    /// promise is awaited.
    pub async fn evaluate(&self, expression: &str) -> langchain_core::Result<Value> {
        let wrapped = format!(
            "(async () => {{ const v = ({expression}\n); return typeof v === 'function' ? await v() : v; }})()"
        );
        Ok(self.evaluate_value(&wrapped).await.map_err(|e| e.of_call("Page.evaluate", &[]))?)
    }

    /// `page.content()`: the document's HTML with its doctype.
    pub async fn content(&self) -> langchain_core::Result<String> {
        Ok(self.content_text().await?)
    }

    pub(crate) async fn content_text(&self) -> Result<String, BrowserError> {
        const DOCUMENT_CONTENT: &str = "(() => { let content = ''; \
            if (document.doctype) content = new XMLSerializer().serializeToString(document.doctype); \
            const root = document.documentElement; \
            if (!root) return content; return content + root.outerHTML; })()";
        match self.evaluate_utility(DOCUMENT_CONTENT).await {
            Ok(Value::String(html)) => Ok(html),
            _ => Err(BrowserError::new(
                "Unable to retrieve content because the page is navigating and changing the content."
                    .into(),
            )
            .of_call("Page.content", &[])),
        }
    }

    /// `document.title`.
    pub async fn title(&self) -> langchain_core::Result<String> {
        let title = self.evaluate_utility("document.title").await?;
        Ok(title.as_str().unwrap_or_default().to_owned())
    }

    /// `page.inner_text(selector)`: the `innerText` of the one element the
    /// selector matches.
    pub async fn inner_text(&self, selector: &str) -> langchain_core::Result<String> {
        Ok(self.inner_text_of(selector).await?)
    }

    pub(crate) async fn inner_text_of(&self, selector: &str) -> Result<String, BrowserError> {
        const TIMEOUT: Duration = Duration::from_secs(30);
        let log = vec![format!("waiting for {}", self.as_locator(selector).await)];
        // `frame.innerText` through `_waitForFunctionOnSelector`, not strict.
        let text = self
            .retry(TIMEOUT, || async {
                let value = self
                    .call_on_selector(
                        selector,
                        false,
                        "if (elements.length) injected.markTargetElements(new Set([elements[0]])); \
                         else injected.markTargetElements(new Set()); \
                         injected.checkDeprecatedSelectorUsage(info.parsed, elements); \
                         if (info.strict && elements.length > 1) \
                           throw injected.strictModeViolationError(info.parsed, elements); \
                         if (!elements.length) return null; \
                         const element = elements[0]; \
                         if (element.namespaceURI !== 'http://www.w3.org/1999/xhtml') \
                           throw injected.createStacklessError('Node is not an HTMLElement'); \
                         return { result: element.innerText };",
                        true,
                    )
                    .await?;
                Ok(value["result"].as_str().map(str::to_owned))
            })
            .await;
        text.map_err(|e| e.with_log(log).of_call("Page.inner_text", &[]))
    }

    /// Removes the visible elements `selector` matches, as Python's
    /// `UnstructuredHtmlEvaluator`: `locator.all()` counts them, then each
    /// `nth` locator is resolved again, so removing one moves the later
    /// ones up and some of them are skipped.
    pub(crate) async fn remove_visible(&self, selector: &str) -> Result<(), BrowserError> {
        let count = self.query_count(selector).await.map_err(|e| e.of_call("Locator.all", &[]))?;
        for index in 0..count {
            let nth = format!("{selector} >> nth={index}");
            if self.is_visible(&nth).await? {
                self.evaluate_on_selector(&nth, "element => element.remove()").await?;
            }
        }
        Ok(())
    }

    /// Closes the page, as `page.close()`.
    pub(crate) async fn close(&self) {
        let _ = self.conn.call(None, "Target.closeTarget", json!({"targetId": self.target})).await;
    }
}

/// Waits until `check` gives a result for the page's state.
async fn wait_for<T>(
    state: &mut watch::Receiver<PageState>,
    mut check: impl FnMut(&PageState) -> Option<Result<T, BrowserError>>,
) -> Result<T, BrowserError> {
    loop {
        {
            let current = state.borrow_and_update();
            if let Some(result) = check(&current) {
                return result;
            }
            if current.closed {
                return Err(BrowserError::closed());
            }
        }
        if state.changed().await.is_err() {
            return Err(BrowserError::closed());
        }
    }
}

/// Keeps a page's state from its events, and answers its paused requests.
#[allow(clippy::too_many_arguments)]
async fn track(
    conn: Arc<Connection>,
    session: String,
    target: String,
    mut events: tokio::sync::mpsc::UnboundedReceiver<Event>,
    mut browser_events: tokio::sync::mpsc::UnboundedReceiver<Event>,
    state: watch::Sender<PageState>,
    credentials: Option<(String, String)>,
    fulfill: Arc<std::sync::atomic::AtomicBool>,
) {
    loop {
        let event = tokio::select! {
            event = events.recv() => event,
            event = browser_events.recv() => match event {
                Some(event) if event.method == "Target.detachedFromTarget"
                    && (event.params["sessionId"] == session.as_str()
                        || event.params["targetId"] == target.as_str()) => Some(event),
                Some(_) => continue,
                None => None,
            },
        };
        let Some(event) = event else {
            state.send_modify(|s| s.closed = true);
            return;
        };
        let p = &event.params;
        match event.method.as_str() {
            "Target.detachedFromTarget" | "Inspector.detached" => {
                state.send_modify(|s| s.closed = true);
                return;
            }
            "Inspector.targetCrashed" => state.send_modify(|s| s.crashed = true),
            "Runtime.executionContextCreated" => {
                let context = &p["context"];
                let aux = &context["auxData"];
                if aux["isDefault"] == true {
                    let id = context["id"].as_i64();
                    state.send_modify(|s| {
                        if aux["frameId"] == s.frame_id.as_str() {
                            s.main_context = id;
                        }
                    });
                }
            }
            "Runtime.executionContextDestroyed" => {
                let id = p["executionContextId"].as_i64();
                state.send_modify(|s| {
                    if s.main_context == id {
                        s.main_context = None;
                    }
                });
            }
            "Runtime.executionContextsCleared" => state.send_modify(|s| s.main_context = None),
            "Page.frameNavigated" => {
                let frame = &p["frame"];
                if frame.get("parentId").is_none() {
                    let loader = frame["loaderId"].as_str().unwrap_or_default().to_owned();
                    let url = frame["url"].as_str().unwrap_or_default().to_owned();
                    state.send_modify(|s| {
                        s.frame_id = frame["id"].as_str().unwrap_or(&s.frame_id).to_owned();
                        s.url = url;
                        s.fired.entry(loader.clone()).or_default().insert("commit");
                        s.loader = Some(loader);
                    });
                }
            }
            "Page.navigatedWithinDocument" => {
                let url = p["url"].as_str().unwrap_or_default().to_owned();
                state.send_modify(|s| {
                    if p["frameId"] == s.frame_id.as_str() {
                        s.url = url;
                        s.same_document += 1;
                    }
                });
            }
            "Page.lifecycleEvent" => {
                let name = match p["name"].as_str() {
                    Some("init") => "commit",
                    Some("DOMContentLoaded") => "domcontentloaded",
                    Some("load") => "load",
                    Some("networkIdle") => "networkidle",
                    _ => continue,
                };
                let loader = p["loaderId"].as_str().unwrap_or_default().to_owned();
                state.send_modify(|s| {
                    if p["frameId"] == s.frame_id.as_str() {
                        if name == "commit" {
                            // `init` starts a new document.
                            s.fired.entry(loader.clone()).or_default().insert(name);
                            s.loader = Some(loader);
                        } else {
                            s.fired.entry(loader).or_default().insert(name);
                        }
                    }
                });
            }
            "Network.responseReceived" => {
                let request = p["requestId"].as_str().unwrap_or_default();
                if p["type"] == "Document" && p["loaderId"] == request {
                    let response = &p["response"];
                    let headers = response["headers"]
                        .as_object()
                        .map(|h| {
                            h.iter()
                                .map(|(k, v)| {
                                    (
                                        k.to_ascii_lowercase(),
                                        v.as_str().unwrap_or_default().to_owned(),
                                    )
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let response = PageResponse {
                        url: response["url"].as_str().unwrap_or_default().to_owned(),
                        status: response["status"]
                            .as_u64()
                            .and_then(|s| u16::try_from(s).ok())
                            .unwrap_or_default(),
                        status_text: response["statusText"].as_str().unwrap_or_default().to_owned(),
                        headers,
                    };
                    let request = request.to_owned();
                    state.send_modify(|s| {
                        s.responses.insert(request, response);
                    });
                }
            }
            "Network.loadingFailed" => {
                let request = p["requestId"].as_str().unwrap_or_default().to_owned();
                if p["type"] == "Document" {
                    let mut error = p["errorText"].as_str().unwrap_or_default().to_owned();
                    if p["canceled"] == true && error.is_empty() {
                        error = "net::ERR_ABORTED".into();
                    }
                    state.send_modify(|s| {
                        s.failures.insert(request, error);
                    });
                }
            }
            "Fetch.requestPaused" => {
                let id = p["requestId"].clone();
                let conn = Arc::clone(&conn);
                let session = session.clone();
                let empty = fulfill.load(std::sync::atomic::Ordering::SeqCst);
                tokio::spawn(async move {
                    let (method, params) = if empty {
                        let body =
                            base64::engine::general_purpose::STANDARD.encode("<html></html>");
                        (
                            "Fetch.fulfillRequest",
                            json!({
                                "requestId": id, "responseCode": 200, "body": body,
                                "responseHeaders": [{"name": "Content-Type", "value": "text/html"}],
                            }),
                        )
                    } else {
                        ("Fetch.continueRequest", json!({"requestId": id}))
                    };
                    let _ = conn.call(Some(&session), method, params).await;
                });
            }
            "Fetch.authRequired" => {
                let id = p["requestId"].clone();
                let conn = Arc::clone(&conn);
                let session = session.clone();
                let response = match &credentials {
                    Some((user, password)) => json!({
                        "response": "ProvideCredentials", "username": user, "password": password,
                    }),
                    None => json!({"response": "CancelAuth"}),
                };
                tokio::spawn(async move {
                    let _ = conn
                        .call(
                            Some(&session),
                            "Fetch.continueWithAuth",
                            json!({"requestId": id, "authChallengeResponse": response}),
                        )
                        .await;
                });
            }
            _ => {}
        }
    }
}

/// Playwright's `InjectedScript` (playwright-core 1.65.2): its selector
/// engines, element states and locator texts.
const INJECTED_SCRIPT: &str = include_str!("playwright/injected_script.js");

/// Playwright's `StorageScript` (playwright-core 1.65.2): restores the
/// storage of an origin.
const STORAGE_SCRIPT: &str = include_str!("playwright/storage_script.js");

/// What Playwright's server does with a selector before the injected script
/// queries it.
const SELECTORS_SCRIPT: &str = include_str!("playwright/selectors.js");

/// The message of a JavaScript exception, as Playwright's
/// `getExceptionMessage`.
fn exception_message(details: &Value) -> String {
    if let Some(exception) = details.get("exception") {
        if let Some(description) = exception["description"].as_str() {
            return description.to_owned();
        }
        return match &exception["value"] {
            Value::String(text) => text.clone(),
            Value::Null => "undefined".into(),
            value => value.to_string(),
        };
    }
    details["text"].as_str().unwrap_or("Evaluation failed").to_owned()
}

/// Reads a `storage_state` file, as Playwright's `new_context` does.
pub(crate) async fn read_storage_state(path: &PathBuf) -> Result<Value, BrowserError> {
    let text = tokio::fs::read_to_string(path)
        .await
        .map_err(|e| BrowserError::new(format!("{e}: '{}'", path.display())))?;
    serde_json::from_str::<Value>(&text)
        .map_err(|e| BrowserError::new(format!("the storage state is not JSON: {e}")))
}
