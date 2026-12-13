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
use tokio::sync::{Mutex, mpsc, watch};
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
    /// Every frame of the page, the main one included.
    frames: HashMap<String, FrameInfo>,
    /// The sequence number the next frame gets.
    next_seq: u64,
    crashed: bool,
    closed: bool,
}

/// A frame of a page.
#[derive(Debug, Clone)]
struct FrameInfo {
    /// The session that drives it: the page's own, or that of an
    /// out-of-process frame.
    session: String,
    /// Playwright's `frame.seq`, in the order the frames became known.
    seq: u64,
    parent: Option<String>,
    /// Its current document.
    loader: Option<String>,
    /// The page's own JavaScript context of its document.
    context: Option<i64>,
}

/// A frame a selector's last chunk is queried in, as Playwright's
/// `resolveFramesForSelector` gives it.
#[derive(Debug)]
struct Resolved {
    frame: String,
    info: Value,
    world: World,
    frame_visible: bool,
}

/// The world `info` (`{parsed, world, strict}`) is queried in.
fn world_of(info: &Value) -> World {
    if info["world"] == "main" { World::Main } else { World::Utility }
}

/// A chunk's `info`, or the error parsing it gave.
fn chunk_info(chunk: &Value) -> Result<Value, BrowserError> {
    if let Some(error) = chunk["error"].as_str() {
        return Err(BrowserError::non_retriable(error.to_owned()));
    }
    Ok(chunk["info"].clone())
}

/// A JavaScript world of a document: the page's own, or Playwright's
/// utility world, which the page's scripts do not see.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum World {
    Main,
    Utility,
}

/// The utility world and Playwright's injected script in each world, for
/// the document `loader` of a frame driven by `session`.
#[derive(Debug, Default)]
struct FrameWorlds {
    loader: Option<String>,
    session: String,
    utility: Option<Value>,
    scripts: HashMap<World, String>,
}

/// The worlds of each frame.
type Worlds = HashMap<String, FrameWorlds>;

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
        let (inbox, events) = mpsc::unbounded_channel();
        conn.subscribe_into(Some(&session), inbox.clone());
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
        add_frame_tree(&mut initial, &tree["frameTree"], &session, None);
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
        // Out-of-process frames, as Playwright follows them.
        conn.call(
            s,
            "Target.setAutoAttach",
            json!({"autoAttach": true, "waitForDebuggerOnStart": true, "flatten": true}),
        )
        .await?;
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
        let tracker = Tracker {
            conn: Arc::clone(&conn),
            session: session.clone(),
            target: target.clone(),
            inbox,
            state: sender,
            credentials: context.options.credentials.clone(),
            user_agent: context.options.user_agent.clone(),
            fulfill: Arc::clone(&fulfill),
        };
        let tracker = tokio::spawn(track(tracker, events, closing));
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

    /// The id of the main frame.
    fn main_frame(&self) -> String {
        self.state.borrow().frame_id.clone()
    }

    /// What is known of `frame`.
    fn frame(&self, frame: &str) -> Result<FrameInfo, BrowserError> {
        self.state
            .borrow()
            .frames
            .get(frame)
            .cloned()
            .ok_or_else(|| BrowserError::new("Frame was detached".into()))
    }

    /// The worlds of the current document of `frame`, cleared when the
    /// document or its session has changed.
    async fn frame_worlds(
        &self,
        frame: &str,
        info: &FrameInfo,
    ) -> tokio::sync::MappedMutexGuard<'_, FrameWorlds> {
        let worlds = self.worlds.lock().await;
        tokio::sync::MutexGuard::map(worlds, |worlds| {
            let entry = worlds.entry(frame.to_owned()).or_default();
            if entry.loader != info.loader || entry.session != info.session {
                *entry = FrameWorlds {
                    loader: info.loader.clone(),
                    session: info.session.clone(),
                    ..FrameWorlds::default()
                };
            }
            entry
        })
    }

    /// The context of the utility world of `frame`'s current document.
    async fn utility_context(
        &self,
        frame: &str,
        worlds: &mut FrameWorlds,
    ) -> Result<Value, BrowserError> {
        if let Some(context) = &worlds.utility {
            return Ok(context.clone());
        }
        let world = self
            .conn
            .call(
                Some(&worlds.session),
                "Page.createIsolatedWorld",
                json!({
                    "frameId": frame,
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
        const GONE: [&str; 6] = [
            "Cannot find context with specified id",
            "Could not find object with given id",
            "Execution context was destroyed",
            "Cannot find default execution context",
            "Inspected target navigated or closed",
            "Frame with the given id was not found",
        ];
        if GONE.iter().any(|g| error.message.contains(g)) {
            self.worlds.lock().await.clear();
        }
    }

    /// Evaluates `expression` in Playwright's utility world of the main
    /// frame, returning its JSON value.
    async fn evaluate_utility(&self, expression: &str) -> Result<Value, BrowserError> {
        let main = self.main_frame();
        let info = self.frame(&main)?;
        let context = {
            let mut worlds = self.frame_worlds(&main, &info).await;
            self.utility_context(&main, &mut worlds).await?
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

    /// Waits for the page's own context of `frame`, as `frame.context("main")`.
    async fn main_context(&self, frame: &str) -> Result<Option<i64>, BrowserError> {
        if frame == self.main_frame() {
            // The target's default context when there is none yet.
            return Ok(self.state.borrow().frames.get(frame).and_then(|f| f.context));
        }
        let mut state = self.state.clone();
        wait_for(&mut state, |s| match s.frames.get(frame) {
            None => Some(Err(BrowserError::new("Frame was detached".into()))),
            Some(f) => f.context.map(|c| Ok(Some(c))),
        })
        .await
    }

    /// Playwright's injected script in `world` of `frame`, with the selector
    /// helpers: the session of the frame and the object id of
    /// `{injected, selectors}`.
    async fn injected_script(
        &self,
        frame: &str,
        world: World,
    ) -> Result<(String, String), BrowserError> {
        let main_context =
            if world == World::Main { self.main_context(frame).await? } else { None };
        let info = self.frame(frame)?;
        let mut worlds = self.frame_worlds(frame, &info).await;
        if let Some(script) = worlds.scripts.get(&world) {
            return Ok((info.session, script.clone()));
        }
        let options = json!({
            "isUnderTest": false, "sdkLanguage": "python", "frameSeq": info.seq,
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
            World::Utility => {
                params["contextId"] = self.utility_context(frame, &mut worlds).await?
            }
            World::Main => {
                if let Some(context) = main_context {
                    params["contextId"] = Value::from(context);
                }
            }
        }
        let reply = self.conn.call(Some(&info.session), "Runtime.evaluate", params).await?;
        if let Some(details) = reply.get("exceptionDetails") {
            return Err(BrowserError::non_retriable(exception_message(details)));
        }
        let id = reply["result"]["objectId"]
            .as_str()
            .ok_or_else(|| BrowserError::new("the injected script gave no object".into()))?
            .to_owned();
        worlds.scripts.insert(world, id.clone());
        Ok((info.session, id))
    }

    /// Calls `function` with `this` the injected script of `world` of
    /// `frame` and the call arguments `args` (`{value}` or `{objectId}`):
    /// the frame's session and the result, its JSON value with `by_value`,
    /// else the remote object.
    async fn call_injected(
        &self,
        frame: &str,
        world: World,
        function: &str,
        args: Vec<Value>,
        by_value: bool,
    ) -> Result<(String, Value), BrowserError> {
        let (session, script) = self.injected_script(frame, world).await?;
        let reply = self
            .conn
            .call(
                Some(&session),
                "Runtime.callFunctionOn",
                json!({
                    "functionDeclaration": function,
                    "objectId": script,
                    "arguments": args,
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
        let result = reply["result"].clone();
        Ok((session, if by_value { result["value"].clone() } else { result }))
    }

    async fn release(&self, session: &str, object_id: &str) {
        let _ = self
            .conn
            .call(Some(session), "Runtime.releaseObject", json!({"objectId": object_id}))
            .await;
    }

    /// The selector split at the frames it enters, as
    /// `resolveFramesForSelector` starts: whether it starts in any frame, and
    /// each chunk's `info` or the error parsing it gives.
    async fn split_selector(
        &self,
        selector: &str,
        strict: bool,
    ) -> Result<(bool, Vec<Value>), BrowserError> {
        let (_, split) = self
            .call_injected(
                &self.main_frame(),
                World::Utility,
                "function(selector, strict) { return this.selectors.split(selector, strict); }",
                vec![json!({"value": selector}), json!({"value": strict})],
                true,
            )
            .await?;
        if let Some(error) = split["error"].as_str() {
            return Err(BrowserError::non_retriable(error.to_owned()));
        }
        let chunks = split["chunks"].as_array().cloned().unwrap_or_default();
        Ok((split["anyFrame"] == true, chunks))
    }

    /// `_jumpToAriaRefFrameIfNeeded`: the frame an `aria-ref=f<seq>e<n>`
    /// selector names.
    fn jump_to_aria_ref_frame(
        &self,
        selector: &str,
        info: &Value,
        frame: String,
    ) -> Result<String, BrowserError> {
        let part = &info["parsed"]["parts"][0];
        if part["name"] != "aria-ref" {
            return Ok(frame);
        }
        let body = part["body"].as_str().unwrap_or_default();
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        let Some((seq, element)) = body.strip_prefix('f').and_then(|rest| rest.split_once('e'))
        else {
            return Ok(frame);
        };
        if !digits(seq) || !digits(element) {
            return Ok(frame);
        }
        let seq = seq.parse::<u64>().ok();
        let state = self.state.borrow();
        state.frames.iter().find(|(_, f)| Some(f.seq) == seq).map(|(id, _)| id.clone()).ok_or_else(
            || {
                BrowserError::non_retriable(format!(
                    "Invalid frame in aria-ref selector \"{selector}\""
                ))
            },
        )
    }

    /// `_queryFrames`: the frames of the `<iframe>`s `info` matches in
    /// `frame`, with whether each is visible.
    async fn query_frames(
        &self,
        frame: &str,
        info: &Value,
        parent_visible: bool,
    ) -> Result<Vec<(String, bool)>, BrowserError> {
        const QUERY: &str = "function(info) { const injected = this.injected; \
            const elements = injected.querySelectorAll(info.parsed, document); \
            if (info.strict && elements.length > 1) \
              throw injected.strictModeViolationError(info.parsed, elements); \
            for (const element of elements) { \
              if (element.nodeName !== 'IFRAME' && element.nodeName !== 'FRAME') \
                throw injected.createStacklessError(`Selector \"${this.selectors.stringify(info.parsed)}\" \
            resolved to ${injected.previewNode(element)}, <iframe> was expected`); \
            } \
            return elements; }";
        let world = world_of(info);
        let (session, array) =
            self.call_injected(frame, world, QUERY, vec![json!({"value": info})], false).await?;
        let Some(array) = array["objectId"].as_str() else { return Ok(Vec::new()) };
        let result = async {
            let visible = if parent_visible {
                let (_, visible) = self
                    .call_injected(
                        frame,
                        world,
                        "function(elements) { \
                         return elements.map(e => this.injected.utils.isElementVisible(e)); }",
                        vec![json!({"objectId": array})],
                        true,
                    )
                    .await?;
                visible.as_array().cloned().unwrap_or_default()
            } else {
                Vec::new()
            };
            let properties = self
                .conn
                .call(
                    Some(&session),
                    "Runtime.getProperties",
                    json!({"objectId": array, "ownProperties": true}),
                )
                .await?;
            let mut frames = Vec::new();
            let mut index = 0;
            for property in properties["result"].as_array().into_iter().flatten() {
                if property["enumerable"] != true || property.get("value").is_none() {
                    continue;
                }
                let value = &property["value"];
                if let Some(id) = value["objectId"].as_str() {
                    if value["subtype"] == "node" {
                        let node = self
                            .conn
                            .call(Some(&session), "DOM.describeNode", json!({"objectId": id}))
                            .await;
                        let content = node
                            .ok()
                            .and_then(|n| n["node"]["frameId"].as_str().map(str::to_owned));
                        if let Some(content) =
                            content.filter(|c| self.state.borrow().frames.contains_key(c))
                        {
                            frames.push((
                                content,
                                parent_visible && visible.get(index) == Some(&Value::Bool(true)),
                            ));
                        }
                    }
                    self.release(&session, id).await;
                }
                index += 1;
            }
            Ok(frames)
        }
        .await;
        self.release(&session, array).await;
        result
    }

    /// `_resolveChainedSelector`: the frame the last chunk is queried in,
    /// from `start`.
    async fn resolve_chained(
        &self,
        selector: &str,
        start: String,
        chunks: &[Value],
        start_visible: bool,
    ) -> Result<Option<Resolved>, BrowserError> {
        let mut frame = start;
        let mut frame_visible = start_visible;
        let Some((last, entered)) = chunks.split_last() else { return Ok(None) };
        for chunk in entered {
            let info = chunk_info(chunk)?;
            frame = self.jump_to_aria_ref_frame(selector, &info, frame)?;
            let frames = self.query_frames(&frame, &info, frame_visible).await?;
            let Some((first, visible)) = frames.into_iter().next() else { return Ok(None) };
            frame = first;
            frame_visible = visible;
        }
        let info = chunk_info(last)?;
        let frame = self.jump_to_aria_ref_frame(selector, &info, frame)?;
        Ok(Some(Resolved { frame, world: world_of(&info), info, frame_visible }))
    }

    /// `resolveFramesForSelector` from the main frame.
    async fn resolve_frames(
        &self,
        selector: &str,
        strict: bool,
    ) -> Result<Vec<Resolved>, BrowserError> {
        let (any_frame, chunks) = self.split_selector(selector, strict).await?;
        let main = self.main_frame();
        if !any_frame {
            return Ok(self
                .resolve_chained(selector, main, &chunks, true)
                .await?
                .into_iter()
                .collect());
        }
        let mut resolved: Vec<Resolved> = Vec::new();
        for (start, visible) in self.any_frame_candidates(&main).await? {
            let Some(found) = self.resolve_chained(selector, start, &chunks, visible).await? else {
                continue;
            };
            if resolved.iter().all(|r| r.frame != found.frame) {
                resolved.push(found);
            }
        }
        Ok(resolved)
    }

    /// `_anyFrameCandidates`: `main` and the frames below it, depth first.
    async fn any_frame_candidates(&self, main: &str) -> Result<Vec<(String, bool)>, BrowserError> {
        let (_, frames) = self
            .call_injected(
                main,
                World::Utility,
                "function() { return this.selectors.frames(); }",
                Vec::new(),
                true,
            )
            .await?;
        let mut result = Vec::new();
        let mut pending = vec![(main.to_owned(), true)];
        while let Some((frame, visible)) = pending.pop() {
            result.push((frame.clone(), visible));
            let children = self.query_frames(&frame, &frames, visible).await?;
            pending.extend(children.into_iter().rev());
        }
        Ok(result)
    }

    /// `_callOnSelectorInternal`: calls `function` (of
    /// `{injected, elements, info, frameVisible}` and `arg`) in the frame
    /// the selector resolves to; `None` when it matches nothing. Without
    /// `by_value` the result is the remote object.
    async fn call_on_selector(
        &self,
        selector: &str,
        strict: bool,
        function: &str,
        arg: Value,
        mark_targets: Option<&str>,
        by_value: bool,
    ) -> Result<Option<(Resolved, String, Value)>, BrowserError> {
        const CALL: &str = "function(params) { const injected = this.injected; \
            const elements = injected.querySelectorAll(params.info.parsed, document); \
            if (params.markTargets === 'all') injected.markTargetElements(new Set(elements)); \
            else if (params.markTargets === 'first' && elements.length) \
              injected.markTargetElements(new Set([elements[0]])); \
            else if (params.markTargets === 'first') injected.markTargetElements(new Set()); \
            injected.checkDeprecatedSelectorUsage(params.info.parsed, elements); \
            if (params.info.strict && elements.length > 1) \
              throw injected.strictModeViolationError(params.info.parsed, elements); \
            if (!elements.length) return '--playwright--no--result--value--'; \
            const func = injected.eval('(' + params.functionText + ')'); \
            return func({ injected, elements, info: params.info, frameVisible: params.frameVisible }, params.arg); }";
        let mut aggregated = None;
        for resolved in self.resolve_frames(selector, strict).await? {
            let params = json!({
                "info": resolved.info, "frameVisible": resolved.frame_visible,
                "functionText": function, "arg": arg, "markTargets": mark_targets,
            });
            let (session, result) = self
                .call_injected(
                    &resolved.frame,
                    resolved.world,
                    CALL,
                    vec![json!({"value": params})],
                    by_value,
                )
                .await?;
            let value = if by_value { &result } else { &result["value"] };
            if value == "--playwright--no--result--value--" {
                continue;
            }
            if aggregated.is_some() {
                if let Some(id) = result["objectId"].as_str() {
                    self.release(&session, id).await;
                }
                return Err(BrowserError::non_retriable(
                    "frameLocator() matched elements in multiple frames.".into(),
                ));
            }
            aggregated = Some((resolved, session, result));
        }
        Ok(aggregated)
    }

    /// `asLocator("python", selector)`, as Playwright's call logs show a
    /// selector.
    async fn as_locator(&self, selector: &str) -> String {
        self.call_injected(
            &self.main_frame(),
            World::Utility,
            "function(selector) { return this.selectors.asLocator(selector); }",
            vec![json!({"value": selector})],
            true,
        )
        .await
        .ok()
        .and_then(|(_, v)| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| selector.to_owned())
    }

    /// `frame.queryCount(selector)`.
    async fn query_count(&self, selector: &str) -> Result<u64, BrowserError> {
        let count = self
            .call_on_selector(
                selector,
                false,
                "({ elements }) => elements.length",
                Value::Null,
                None,
                true,
            )
            .await?;
        Ok(count.and_then(|(_, _, count)| count.as_u64()).unwrap_or(0))
    }

    /// `locator.is_visible()` of the strict locator `selector`.
    async fn is_visible(&self, selector: &str) -> Result<bool, BrowserError> {
        let visible = self
            .call_on_selector(
                selector,
                true,
                "({ injected, elements, frameVisible }) => \
                 injected.elementState(elements[0], 'visible', frameVisible).matches",
                Value::Null,
                None,
                true,
            )
            .await;
        match visible {
            Ok(visible) => Ok(visible.is_some_and(|(_, _, visible)| visible == true)),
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
    /// `frame.wait_for_selector(state="attached")` gives its element in the
    /// page's world of its frame, then the function `expression` is called
    /// with it.
    async fn evaluate_on_selector(
        &self,
        selector: &str,
        expression: &str,
    ) -> Result<Value, BrowserError> {
        const TIMEOUT: Duration = Duration::from_secs(30);
        let log = vec![format!("waiting for {}", self.as_locator(selector).await)];
        let found = self
            .retry(TIMEOUT, || async {
                let Some((resolved, session, element)) = self
                    .call_on_selector(
                        selector,
                        true,
                        "({ elements }) => elements[0]",
                        Value::Null,
                        None,
                        false,
                    )
                    .await?
                else {
                    return Ok(None);
                };
                let Some(element) = element["objectId"].as_str() else { return Ok(None) };
                // The element in the page's own world; a failure is retried.
                let adopted = self.adopt(&resolved.frame, &session, element).await;
                self.release(&session, element).await;
                Ok(adopted.ok().map(|adopted| (session, adopted)))
            })
            .await;
        let (session, element) =
            found.map_err(|e| e.with_log(log).of_call("Locator.evaluate", &[]))?;
        // `handle.evaluate`, a call of its own.
        let reply = self
            .conn
            .call(
                Some(&session),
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
        self.release(&session, &element).await;
        let reply = reply.map_err(|e| e.of_call("Locator.evaluate", &[]))?;
        if let Some(details) = reply.get("exceptionDetails") {
            return Err(
                BrowserError::new(exception_message(details)).of_call("Locator.evaluate", &[])
            );
        }
        Ok(reply["result"]["value"].clone())
    }

    /// The element `object_id` of `frame` in the frame's own world, as
    /// Playwright's `adoptElementHandle`.
    async fn adopt(
        &self,
        frame: &str,
        session: &str,
        object_id: &str,
    ) -> Result<String, BrowserError> {
        let context = self.main_context(frame).await?;
        let node = self
            .conn
            .call(Some(session), "DOM.describeNode", json!({"objectId": object_id}))
            .await?;
        let mut params = json!({"backendNodeId": node["node"]["backendNodeId"]});
        if let Some(context) = context {
            params["executionContextId"] = Value::from(context);
        }
        let resolved = self.conn.call(Some(session), "DOM.resolveNode", params).await?;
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
        // `frame._waitForFunctionOnSelector` with `frame.innerText`'s
        // callback; `page.inner_text` is not strict.
        const WAIT: &str = "({ injected, elements }, { callbackText, taskData }) => { \
            const callback = injected.eval(callbackText); const element = elements[0]; \
            const value = callback(injected, element, taskData); \
            if (!value) return { success: false }; \
            const log = `  locator resolved to ${injected.previewNode(element)}`; \
            return { log, success: true, value }; }";
        const INNER_TEXT: &str = "(injectedScript, element3) => {\n          \
            if (element3.namespaceURI !== \"http://www.w3.org/1999/xhtml\")\n            \
            throw injectedScript.createStacklessError(\"Node is not an HTMLElement\");\n          \
            return { result: element3.innerText };\n        }";
        let log = vec![format!("waiting for {}", self.as_locator(selector).await)];
        let text = self
            .retry(TIMEOUT, || async {
                let found = self
                    .call_on_selector(
                        selector,
                        false,
                        WAIT,
                        json!({"callbackText": INNER_TEXT}),
                        Some("first"),
                        true,
                    )
                    .await?;
                Ok(found.and_then(|(_, _, value)| {
                    if value["success"] != true {
                        return None;
                    }
                    Some(value["value"]["result"].as_str().unwrap_or_default().to_owned())
                }))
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

/// What a page's tracker answers its sessions with.
struct Tracker {
    conn: Arc<Connection>,
    /// The page's own session.
    session: String,
    target: String,
    /// Where the events of the page's sessions go.
    inbox: mpsc::UnboundedSender<Event>,
    state: watch::Sender<PageState>,
    credentials: Option<(String, String)>,
    user_agent: Option<String>,
    fulfill: Arc<std::sync::atomic::AtomicBool>,
}

/// Adds the frames of a `Page.getFrameTree` node to the state, depth first,
/// as Playwright's `_handleFrameTree`; they belong to `session`.
fn add_frame_tree(state: &mut PageState, node: &Value, session: &str, parent: Option<String>) {
    let frame = &node["frame"];
    let Some(id) = frame["id"].as_str() else { return };
    let loader = frame["loaderId"].as_str().map(str::to_owned);
    let parent = frame["parentId"].as_str().map(str::to_owned).or(parent);
    add_frame(state, id, session, parent);
    if let Some(info) = state.frames.get_mut(id) {
        if info.session != session {
            info.session = session.to_owned();
            info.context = None;
        }
        if loader.is_some() {
            info.loader = loader;
        }
    }
    for child in node["childFrames"].as_array().into_iter().flatten() {
        add_frame_tree(state, child, session, Some(id.to_owned()));
    }
}

/// Adds a frame not known yet, giving it the next sequence number.
fn add_frame(state: &mut PageState, id: &str, session: &str, parent: Option<String>) {
    if state.frames.contains_key(id) {
        return;
    }
    let seq = state.next_seq;
    state.next_seq += 1;
    state.frames.insert(
        id.to_owned(),
        FrameInfo { session: session.to_owned(), seq, parent, loader: None, context: None },
    );
}

/// Removes a frame and the frames inside it.
fn remove_frame(state: &mut PageState, id: &str) {
    let mut gone = vec![id.to_owned()];
    while let Some(frame) = gone.pop() {
        state.frames.remove(&frame);
        gone.extend(
            state
                .frames
                .iter()
                .filter(|(_, f)| f.parent.as_deref() == Some(frame.as_str()))
                .map(|(id, _)| id.clone()),
        );
    }
}

impl Tracker {
    /// A target attached to one of the page's sessions: an out-of-process
    /// frame is followed as a session of its own, as Playwright does; any
    /// other target is let run and left.
    fn attached(&self, parent: &str, params: &Value) {
        let Some(child) = params["sessionId"].as_str().map(str::to_owned) else { return };
        let info = &params["targetInfo"];
        let conn = Arc::clone(&self.conn);
        if info["type"] != "iframe" {
            let parent = parent.to_owned();
            tokio::spawn(async move {
                let _ = conn.call(Some(&child), "Runtime.runIfWaitingForDebugger", json!({})).await;
                let _ = conn
                    .call(Some(&parent), "Target.detachFromTarget", json!({"sessionId": child}))
                    .await;
            });
            return;
        }
        let frame = info["targetId"].as_str().unwrap_or_default().to_owned();
        let parent_frame = info["parentFrameId"].as_str().map(str::to_owned);
        self.state.send_modify(|s| {
            add_frame(s, &frame, &child, parent_frame);
            if let Some(f) = s.frames.get_mut(&frame) {
                f.session.clone_from(&child);
                f.context = None;
            }
        });
        self.conn.subscribe_into(Some(&child), self.inbox.clone());
        let inbox = self.inbox.clone();
        let credentials = self.credentials.is_some();
        let user_agent = self.user_agent.clone();
        tokio::spawn(async move {
            let s = Some(child.as_str());
            let _ = conn.call(s, "Page.enable", json!({})).await;
            if let Ok(tree) = conn.call(s, "Page.getFrameTree", json!({})).await {
                let _ = inbox.send(Event {
                    session: Some(child.clone()),
                    method: "LangChain.frameTree".into(),
                    params: tree["frameTree"].clone(),
                });
            }
            let _ = conn.call(s, "Page.setLifecycleEventsEnabled", json!({"enabled": true})).await;
            let _ = conn.call(s, "Runtime.enable", json!({})).await;
            if credentials {
                let patterns =
                    json!({"handleAuthRequests": true, "patterns": [{"urlPattern": "*"}]});
                let _ = conn.call(s, "Fetch.enable", patterns).await;
            }
            if let Some(agent) = user_agent {
                let _ = conn
                    .call(s, "Emulation.setUserAgentOverride", json!({"userAgent": agent}))
                    .await;
            }
            let auto_attach =
                json!({"autoAttach": true, "waitForDebuggerOnStart": true, "flatten": true});
            let _ = conn.call(s, "Target.setAutoAttach", auto_attach).await;
            let _ = conn.call(s, "Runtime.runIfWaitingForDebugger", json!({})).await;
        });
    }
}

/// Keeps a page's state from the events of its sessions, and answers their
/// paused requests.
async fn track(
    tracker: Tracker,
    mut events: mpsc::UnboundedReceiver<Event>,
    mut browser_events: mpsc::UnboundedReceiver<Event>,
) {
    let Tracker { conn, session, target, state, credentials, fulfill, .. } = &tracker;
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
        let Some(from) = event.session.clone() else {
            // The page's own session was detached.
            state.send_modify(|s| s.closed = true);
            return;
        };
        let main = from == *session;
        let p = &event.params;
        match event.method.as_str() {
            "Target.detachedFromTarget" => {
                let child = p["sessionId"].as_str().unwrap_or_default();
                state.send_modify(|s| {
                    let frames: Vec<String> = s
                        .frames
                        .iter()
                        .filter(|(_, f)| f.session == child)
                        .map(|(id, _)| id.clone())
                        .collect();
                    for frame in frames {
                        remove_frame(s, &frame);
                    }
                });
            }
            "Target.attachedToTarget" => tracker.attached(&from, p),
            "LangChain.frameTree" => state.send_modify(|s| add_frame_tree(s, p, &from, None)),
            "Inspector.detached" if main => {
                state.send_modify(|s| s.closed = true);
                return;
            }
            "Inspector.targetCrashed" if main => state.send_modify(|s| s.crashed = true),
            "Page.frameAttached" => {
                let id = p["frameId"].as_str().unwrap_or_default();
                let parent = p["parentFrameId"].as_str().map(str::to_owned);
                state.send_modify(|s| add_frame(s, id, &from, parent));
            }
            "Page.frameDetached" => {
                // A frame swapped to another process stays.
                if p["reason"] != "swap" {
                    let id = p["frameId"].as_str().unwrap_or_default();
                    state.send_modify(|s| remove_frame(s, id));
                }
            }
            "Runtime.executionContextCreated" => {
                let context = &p["context"];
                let aux = &context["auxData"];
                if aux["isDefault"] == true {
                    let id = context["id"].as_i64();
                    let frame = aux["frameId"].as_str().unwrap_or_default();
                    state.send_modify(|s| {
                        if let Some(f) = s.frames.get_mut(frame).filter(|f| f.session == from) {
                            f.context = id;
                        }
                    });
                }
            }
            "Runtime.executionContextDestroyed" => {
                let id = p["executionContextId"].as_i64();
                state.send_modify(|s| {
                    for f in s.frames.values_mut() {
                        if f.session == from && f.context == id {
                            f.context = None;
                        }
                    }
                });
            }
            "Runtime.executionContextsCleared" => state.send_modify(|s| {
                for f in s.frames.values_mut() {
                    if f.session == from {
                        f.context = None;
                    }
                }
            }),
            "Page.frameNavigated" => {
                let frame = &p["frame"];
                let id = frame["id"].as_str().unwrap_or_default().to_owned();
                let loader = frame["loaderId"].as_str().unwrap_or_default().to_owned();
                if main && frame.get("parentId").is_none() {
                    let url = frame["url"].as_str().unwrap_or_default().to_owned();
                    state.send_modify(|s| {
                        if s.frame_id != id {
                            if let Some(info) = s.frames.remove(&s.frame_id) {
                                s.frames.insert(id.clone(), info);
                            }
                            s.frame_id.clone_from(&id);
                        }
                        s.url = url;
                        s.fired.entry(loader.clone()).or_default().insert("commit");
                        s.loader = Some(loader.clone());
                    });
                }
                let parent = frame["parentId"].as_str().map(str::to_owned);
                state.send_modify(|s| {
                    add_frame(s, &id, &from, parent);
                    if let Some(f) = s.frames.get_mut(&id) {
                        f.loader = Some(loader);
                    }
                });
            }
            "Page.navigatedWithinDocument" if main => {
                let url = p["url"].as_str().unwrap_or_default().to_owned();
                state.send_modify(|s| {
                    if p["frameId"] == s.frame_id.as_str() {
                        s.url = url;
                        s.same_document += 1;
                    }
                });
            }
            "Page.lifecycleEvent" if main => {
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
                            let main_frame = s.frame_id.clone();
                            if let Some(f) = s.frames.get_mut(&main_frame) {
                                f.loader = Some(loader.clone());
                            }
                            s.loader = Some(loader);
                        } else {
                            s.fired.entry(loader).or_default().insert(name);
                        }
                    }
                });
            }
            "Network.responseReceived" if main => {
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
            "Network.loadingFailed" if main => {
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
                let conn = Arc::clone(conn);
                let empty = main && fulfill.load(std::sync::atomic::Ordering::SeqCst);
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
                    let _ = conn.call(Some(&from), method, params).await;
                });
            }
            "Fetch.authRequired" => {
                let id = p["requestId"].clone();
                let conn = Arc::clone(conn);
                let response = match credentials {
                    Some((user, password)) => json!({
                        "response": "ProvideCredentials", "username": user, "password": password,
                    }),
                    None => json!({"response": "CancelAuth"}),
                };
                tokio::spawn(async move {
                    let _ = conn
                        .call(
                            Some(&from),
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

#[cfg(all(test, feature = "playwright"))]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const ENTER: &str = " >> internal:control=enter-frame >> ";

    /// With `--site-per-process` the frame of another site runs in a process
    /// of its own, as in Chrome, and is reached through a session of its
    /// own; what the selectors do there is what Python's Playwright does.
    #[tokio::test]
    async fn out_of_process_frames_are_followed() {
        if std::env::var("LANGCHAIN_TEST_BROWSER").as_deref() != Ok("1") {
            eprintln!("skipped: LANGCHAIN_TEST_BROWSER is not 1");
            return;
        }
        let server = MockServer::start().await;
        for (route, file) in [
            ("/frames", include_str!("../../../tests/data/playwright_frames/frames.html")),
            ("/child", include_str!("../../../tests/data/playwright_frames/child.html")),
        ] {
            Mock::given(method("GET"))
                .and(path(route))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_raw(file.as_bytes().to_vec(), "text/html; charset=utf-8"),
                )
                .mount(&server)
                .await;
        }
        let port = server.address().port().to_string();
        let url = format!("{}/frames", server.uri());
        let reference: Value = serde_json::from_str(include_str!(
            "../../../tests/data/playwright_frames/reference.json"
        ))
        .unwrap();
        let options = LaunchOptions {
            headless: true,
            args: vec!["--site-per-process".into()],
            ..LaunchOptions::default()
        };
        let browser = Browser::launch(&options).await.unwrap();
        let context = browser.new_context(ContextOptions::default()).await.unwrap();
        let open = || async {
            let page = context.new_page().await.unwrap();
            page.goto(&url, "load", None).await.unwrap();
            let sessions: HashSet<String> = page
                .state
                .borrow()
                .frames
                .values()
                .filter(|f| f.session != page.session)
                .map(|f| f.session.clone())
                .collect();
            // The frame of localhost, and the one inside it, have a session
            // of their own.
            assert_eq!(sessions.len(), 1);
            page
        };
        for (selector, expected) in reference["remove"].as_object().unwrap() {
            let page = open().await;
            let got = match page.remove_visible(selector).await {
                Ok(()) => {
                    let mut frames = Vec::new();
                    for frame in [
                        format!("#same{ENTER}body"),
                        format!("#cross{ENTER}body"),
                        format!("#hidden{ENTER}body"),
                        format!("#same{ENTER}#inner{ENTER}body"),
                        format!("#cross{ENTER}#inner{ENTER}body"),
                    ] {
                        frames.push(page.inner_text_of(&frame).await.unwrap());
                    }
                    let html = page.content_text().await.unwrap().replace(&port, "PORT");
                    json!({"ok": html, "frames": frames})
                }
                Err(error) => json!({"error": error.to_string().replace(&port, "PORT")}),
            };
            assert_eq!(&got, expected, "{selector}");
            page.close().await;
        }
        let page = open().await;
        for (selector, expected) in reference["inner_text"].as_object().unwrap() {
            let got = match page.inner_text_of(selector).await {
                Ok(text) => json!({"ok": text}),
                Err(error) => json!({"error": error.to_string().replace(&port, "PORT")}),
            };
            assert_eq!(&got, expected, "{selector}");
        }
        page.close().await;
        context.close().await;
        browser.close().await;
    }
}
