//! Starting Chromium as Playwright's `chromium.launch` does: its switches, a
//! fresh profile, and the DevTools endpoint the browser prints.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

use super::BrowserError;

/// Playwright's default launch timeout.
const LAUNCH_TIMEOUT: Duration = Duration::from_secs(180);

/// `disabledFeatures` of Playwright's `chromiumSwitches`.
const DISABLED_FEATURES: [&str; 17] = [
    "AvoidUnnecessaryBeforeUnloadCheckSync",
    "DestroyProfileOnBrowserClose",
    "HttpsUpgrades",
    "HttpsFirstBalancedModeAutoEnable",
    "LensOverlay",
    "MediaRouter",
    "PaintHolding",
    "SuppressFullscreenFromUnfocusedView",
    "ThirdPartyStoragePartitioning",
    "AvoidCorsURLLoaderRestartOnRedirect",
    "TcpPortRandomizationWin",
    "OptimizationHints",
    "NetworkTimeServiceQuerying",
    "AimEnabled",
    "PreconnectToSearch",
    "msForceBrowserSignIn",
    "msEdgeUpdateLaunchServicesPreferredVersion",
];

/// `enabledFeatures` of Playwright's `chromiumSwitches`.
const ENABLED_FEATURES: [&str; 2] =
    ["CDPScreenshotNewSurface", "SkipListAccountsWithoutGaiaCookies"];

/// The rest of Playwright's `chromiumSwitches`, in order around the two
/// feature lists.
const SWITCHES_BEFORE: [&str; 13] = [
    "--disable-field-trial-config",
    "--disable-background-networking",
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-back-forward-cache",
    "--disable-breakpad",
    "--disable-component-extensions-with-background-pages",
    "--disable-component-update",
    "--no-default-browser-check",
    "--disable-default-apps",
    "--disable-dev-shm-usage",
    "--disable-edgeupdater",
    "--disable-extensions",
];
const SWITCHES_AFTER: [&str; 23] = [
    "--allow-pre-commit-input",
    "--disable-hang-monitor",
    "--disable-ipc-flooding-protection",
    "--disable-popup-blocking",
    "--disable-prompt-on-repost",
    "--disable-renderer-backgrounding",
    "--disable-updater-scheduler",
    "--force-color-profile=srgb",
    "--metrics-recording-only",
    "--optimization-guide-performance-class=8",
    "--no-first-run",
    "--password-store=basic",
    "--use-mock-keychain",
    "--no-service-autorun",
    "--disable-search-engine-choice-screen",
    "--unsafely-disable-devtools-self-xss-warnings",
    "--enable-unsafe-swiftshader",
    "--edge-skip-compat-layer-relaunch",
    "--disable-stack-profiler",
    "--disable-infobars",
    "--disable-sync",
    "--do-not-de-elevate",
    "--no-sandbox",
];

/// A proxy for every request of the browser, Playwright's `proxy` launch
/// option.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BrowserProxy {
    /// `server`: `http://myproxy.com:3128`, `socks5://myproxy.com:3128`, or
    /// `myproxy.com:3128` (HTTP).
    pub server: String,
    /// `bypass`: comma-separated domains to reach directly, such as
    /// `".com, chromium.org, .domain.com"`.
    pub bypass: Option<String>,
    /// `username` for an HTTP proxy that asks for it.
    pub username: Option<String>,
    /// `password` for an HTTP proxy that asks for it.
    pub password: Option<String>,
}

impl BrowserProxy {
    /// The user name and password, when the proxy has them.
    pub(crate) fn credentials(&self) -> Option<(String, String)> {
        self.username.as_ref().map(|user| (user.clone(), self.password.clone().unwrap_or_default()))
    }
}

/// What a launch needs.
#[derive(Debug, Clone, Default)]
pub(crate) struct LaunchOptions {
    pub executable: Option<PathBuf>,
    pub headless: bool,
    pub proxy: Option<BrowserProxy>,
    /// Playwright's `args`, after its own switches; the loaders, as
    /// Python's, give none.
    pub args: Vec<String>,
}

/// The switches of Playwright's `_innerDefaultArgs` and `_defaultArgs`
/// for a launched (not persistent) browser, without the pipe.
pub(crate) fn launch_args(
    options: &LaunchOptions,
    user_data_dir: &Path,
) -> Result<Vec<String>, BrowserError> {
    let mut args: Vec<String> = SWITCHES_BEFORE.iter().map(|s| (*s).to_owned()).collect();
    args.push(format!("--disable-features={}", DISABLED_FEATURES.join(",")));
    args.push(format!("--enable-features={}", ENABLED_FEATURES.join(",")));
    args.extend(SWITCHES_AFTER.iter().map(|s| (*s).to_owned()));
    // `--no-sandbox` is last in `SWITCHES_AFTER` but comes after the
    // headless switches in Playwright.
    args.pop();
    if options.headless {
        args.push("--headless".into());
        args.push("--hide-scrollbars".into());
        args.push("--mute-audio".into());
        args.push(
            "--blink-settings=primaryHoverType=2,availableHoverTypes=2,primaryPointerType=4,availablePointerTypes=4"
                .into(),
        );
    }
    args.push("--no-sandbox".into());
    if let Some(proxy) = &options.proxy {
        let server = url::Url::parse(&proxy.server)
            .map_err(|_| BrowserError::new(format!("Invalid URL: {}", proxy.server)))?;
        if server.scheme() == "socks5" {
            let host = server.host_str().unwrap_or_default();
            args.push(format!("--host-resolver-rules=\"MAP * ~NOTFOUND , EXCLUDE {host}\""));
        }
        args.push(format!("--proxy-server={}", proxy.server));
        let mut rules: Vec<String> = Vec::new();
        if let Some(bypass) = &proxy.bypass {
            rules.extend(
                bypass
                    .split(',')
                    .map(str::trim)
                    .map(|t| if t.starts_with('.') { format!("*{t}") } else { t.to_owned() }),
            );
        }
        if should_proxy_loopback(proxy.bypass.as_deref()) {
            rules.push("<-loopback>".into());
        }
        if !rules.is_empty() {
            args.push(format!("--proxy-bypass-list={}", rules.join(";")));
        }
    }
    args.extend(options.args.iter().cloned());
    args.push(format!("--user-data-dir={}", user_data_dir.display()));
    args.push("--remote-debugging-port=0".into());
    args.push("--no-startup-window".into());
    Ok(args)
}

/// `shouldProxyLoopback` of Playwright.
fn should_proxy_loopback(bypass: Option<&str>) -> bool {
    if std::env::var_os("PLAYWRIGHT_DISABLE_FORCED_CHROMIUM_PROXIED_LOOPBACK")
        .is_some_and(|v| !v.is_empty())
    {
        return false;
    }
    let hosts: Vec<&str> = bypass.unwrap_or_default().split(',').map(str::trim).collect();
    !["localhost", "127.0.0.1", "::1", "[::]", "[::1]", "<loopback>", "<-loopback>"]
        .iter()
        .any(|host| hosts.contains(host))
}

/// A started browser: its process and profile, removed when dropped.
pub(crate) struct Launched {
    pub child: Child,
    pub ws_url: String,
    pub user_data_dir: PathBuf,
}

impl Drop for Launched {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
        if !self.user_data_dir.exists() {
            return;
        }
        // The profile stays locked until the browser's processes have ended.
        let dir = self.user_data_dir.clone();
        std::thread::spawn(move || {
            for _ in 0..50 {
                if std::fs::remove_dir_all(&dir).is_ok() || !dir.exists() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        });
    }
}

impl Launched {
    /// Waits for the process to end (after `Browser.close`), killing it
    /// after five seconds, then removes the profile.
    pub async fn shut_down(mut self) {
        if tokio::time::timeout(Duration::from_secs(5), self.child.wait()).await.is_err() {
            let _ = self.child.kill().await;
        }
        let dir = self.user_data_dir.clone();
        // Files of a just-ended Chromium stay locked until its helper
        // processes have ended too.
        for _ in 0..50 {
            let removing = dir.clone();
            let removed = tokio::task::spawn_blocking(move || std::fs::remove_dir_all(&removing))
                .await
                .map(|r| r.is_ok() || !dir.exists())
                .unwrap_or(false);
            if removed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

/// Starts the browser and waits for its DevTools endpoint.
pub(crate) async fn launch(options: &LaunchOptions) -> Result<Launched, BrowserError> {
    let executable = match &options.executable {
        Some(path) => {
            if !path.exists() {
                return Err(BrowserError::new(format!(
                    "Failed to launch chromium because executable doesn't exist at {}",
                    path.display()
                )));
            }
            path.clone()
        }
        None => find_chromium(options.headless)?,
    };
    let user_data_dir = profile_dir();
    std::fs::create_dir_all(&user_data_dir)
        .map_err(|e| BrowserError::new(format!("the profile could not be created: {e}")))?;
    let args = launch_args(options, &user_data_dir)?;
    let mut command = Command::new(&executable);
    command
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&user_data_dir);
            return Err(BrowserError::new(format!(
                "Failed to launch chromium at {}: {e}",
                executable.display()
            )));
        }
    };
    let Some(stderr) = child.stderr.take() else {
        return Err(BrowserError::new("the browser's output is not readable".into()));
    };
    let mut launched = Launched { child, ws_url: String::new(), user_data_dir };
    let mut lines = BufReader::new(stderr).lines();
    let mut log: Vec<String> = Vec::new();
    let found = tokio::time::timeout(LAUNCH_TIMEOUT, async {
        while let Ok(Some(line)) = lines.next_line().await {
            if let Some(at) = line.find("DevTools listening on ") {
                return Some(line[at + "DevTools listening on ".len()..].trim().to_owned());
            }
            log.push(line);
        }
        None
    })
    .await;
    match found {
        Ok(Some(ws_url)) => launched.ws_url = ws_url,
        Ok(None) => {
            let tail = log.iter().rev().take(20).rev().cloned().collect::<Vec<_>>().join("\n");
            return Err(BrowserError::new(format!(
                "Target page, context or browser has been closed\nBrowser logs:\n\n{tail}"
            )));
        }
        Err(_) => {
            return Err(BrowserError::new(format!(
                "Timeout {}ms exceeded.",
                LAUNCH_TIMEOUT.as_millis()
            )));
        }
    }
    // Keep reading the output, so a full pipe never stops the browser.
    tokio::spawn(async move { while let Ok(Some(_)) = lines.next_line().await {} });
    Ok(launched)
}

/// A new profile folder, as Playwright makes one for each launch.
fn profile_dir() -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or_default();
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir()
        .join(format!("langchain_chromium_profile-{}-{nanos:08x}-{n}", std::process::id()))
}

/// Playwright's browser folder: `PLAYWRIGHT_BROWSERS_PATH`, else its
/// per-user cache.
fn playwright_registry() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("PLAYWRIGHT_BROWSERS_PATH").filter(|p| !p.is_empty()) {
        return (path != "0").then(|| PathBuf::from(path));
    }
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("ms-playwright"))
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches/ms-playwright"))
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .filter(|d| !d.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
            .map(|d| d.join("ms-playwright"))
    }
}

/// The executables a Playwright browser folder may hold.
fn registry_executables(headless_shell: bool) -> &'static [&'static str] {
    if cfg!(windows) {
        if headless_shell {
            &[
                "chrome-headless-shell-win64/chrome-headless-shell.exe",
                "chrome-win/headless_shell.exe",
            ]
        } else {
            &["chrome-win64/chrome.exe", "chrome-win/chrome.exe"]
        }
    } else if cfg!(target_os = "macos") {
        if headless_shell {
            &[
                "chrome-headless-shell-mac-arm64/chrome-headless-shell",
                "chrome-headless-shell-mac-x64/chrome-headless-shell",
                "chrome-mac/headless_shell",
            ]
        } else {
            &[
                "chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
                "chrome-mac-x64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
                "chrome-mac/Chromium.app/Contents/MacOS/Chromium",
            ]
        }
    } else if headless_shell {
        &["chrome-headless-shell-linux64/chrome-headless-shell", "chrome-linux/headless_shell"]
    } else {
        &["chrome-linux64/chrome", "chrome-linux/chrome"]
    }
}

/// The newest browser of Playwright's folder named `prefix-<revision>`.
fn from_registry(registry: &Path, prefix: &str, headless_shell: bool) -> Option<PathBuf> {
    let mut found: Vec<(u64, PathBuf)> = std::fs::read_dir(registry)
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let revision = name.strip_prefix(prefix)?.strip_prefix('-')?.parse::<u64>().ok()?;
            registry_executables(headless_shell)
                .iter()
                .map(|exe| entry.path().join(exe))
                .find(|path| path.is_file())
                .map(|path| (revision, path))
        })
        .collect();
    found.sort_by_key(|(revision, _)| *revision);
    found.pop().map(|(_, path)| path)
}

/// Installed Chrome, Chromium or Edge.
fn system_browser() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if cfg!(windows) {
        for (variable, tail) in [
            ("ProgramFiles", "Google/Chrome/Application/chrome.exe"),
            ("ProgramFiles(x86)", "Google/Chrome/Application/chrome.exe"),
            ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
            ("ProgramFiles", "Chromium/Application/chrome.exe"),
            ("LOCALAPPDATA", "Chromium/Application/chrome.exe"),
            ("ProgramFiles(x86)", "Microsoft/Edge/Application/msedge.exe"),
            ("ProgramFiles", "Microsoft/Edge/Application/msedge.exe"),
        ] {
            if let Some(base) = std::env::var_os(variable) {
                candidates.push(PathBuf::from(base).join(tail));
            }
        }
    } else if cfg!(target_os = "macos") {
        for app in [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ] {
            candidates.push(PathBuf::from(app));
        }
    } else if let Some(path) = std::env::var_os("PATH") {
        for name in [
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "microsoft-edge",
            "microsoft-edge-stable",
        ] {
            candidates.extend(std::env::split_paths(&path).map(|dir| dir.join(name)));
        }
    }
    candidates.into_iter().find(|path| path.is_file())
}

/// The Chromium a launch uses: Playwright's own (its headless shell when
/// headless), else an installed Chrome, Chromium or Edge.
pub(crate) fn find_chromium(headless: bool) -> Result<PathBuf, BrowserError> {
    let registry = playwright_registry();
    let from_playwright = registry.as_deref().and_then(|registry| {
        let shell =
            headless.then(|| from_registry(registry, "chromium_headless_shell", true)).flatten();
        shell.or_else(|| from_registry(registry, "chromium", false))
    });
    from_playwright.or_else(system_browser).ok_or_else(|| {
        BrowserError::new(
            "Executable doesn't exist: no Chromium was found. Install one with \
             `playwright install chromium`, install Chrome or Edge, or give its path."
                .into(),
        )
    })
}
