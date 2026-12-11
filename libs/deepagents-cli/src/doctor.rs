//! `dcode doctor`: install health and diagnostics, Python's `doctor.py`.
//!
//! Prints a grouped, tree-style summary of the running install, update
//! status, tracing and configuration locations, safe to paste into a bug
//! report. It stays offline: the update section reads only the local cache.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::commands::CommandContext;
use crate::config_cmd::{console_print, rich_width};
use crate::configuration::{
    LANGSMITH_PROJECT_DEFAULT, ProviderHealth, classify_env_bool, load_managed_snapshot,
    load_toml_file, managed_snapshot_health,
};
use crate::env::{ENV_PREFIX, Env};
use crate::glyphs::UNICODE_GLYPHS;
use crate::output::write_json;
use crate::stream::Io;

/// A single labeled diagnostic fact, Python's `DiagnosticItem`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticItem {
    /// The label.
    pub label: String,
    /// The value.
    pub value: String,
    /// `false` only for genuine problems.
    pub ok: bool,
}

impl DiagnosticItem {
    fn new(label: &str, value: impl Into<String>) -> Self {
        Self { label: label.to_owned(), value: value.into(), ok: true }
    }

    fn with_ok(label: &str, value: impl Into<String>, ok: bool) -> Self {
        Self { label: label.to_owned(), value: value.into(), ok }
    }
}

/// A named group of items, Python's `DiagnosticSection`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticSection {
    /// The title.
    pub title: String,
    /// The items.
    pub items: Vec<DiagnosticItem>,
}

impl DiagnosticSection {
    /// Whether every item is healthy.
    pub fn ok(&self) -> bool {
        self.items.iter().all(|item| item.ok)
    }
}

// --- Tracing status -----------------------------------------------------------

const TRACING_ENABLE_ENV_VARS: [&str; 4] =
    ["LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING"];
const TRACING_BRIDGED_ENABLE_ENV_VARS: [&str; 2] = ["LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"];
const TRACING_API_KEY_ENV_VARS: [&str; 2] = ["LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"];
const TRACING_ENDPOINT_ENV_VARS: [&str; 2] = ["LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"];
const TRACING_RUNS_ENDPOINTS_ENV_VARS: [&str; 2] =
    ["LANGSMITH_RUNS_ENDPOINTS", "LANGCHAIN_RUNS_ENDPOINTS"];
const LANGSMITH_US_ENDPOINT: &str = "https://api.smith.langchain.com";
const LANGSMITH_GATEWAY_HOST: &str = "smith.langchain.com";

/// LangSmith tracing configuration, Python's `TracingStatus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TracingStatus {
    /// Tracing is on.
    pub enabled: bool,
    /// A flag explicitly turns it off.
    pub explicitly_disabled: bool,
    /// An API key is configured.
    pub has_credentials: bool,
    /// A custom endpoint.
    pub endpoint: Option<String>,
    /// The project.
    pub project: String,
    /// The project is the built-in default.
    pub project_is_default: bool,
    /// The first replica project.
    pub replica_project: Option<String>,
    /// Replica ingestion URLs.
    pub runs_endpoints: Vec<String>,
}

/// Python's `_resolve_env_var_from`.
fn resolve_env_var_from<'e>(env: &'e Env, name: &str) -> Option<&'e str> {
    if !name.starts_with(ENV_PREFIX) {
        let prefixed = format!("{ENV_PREFIX}{name}");
        if env.contains(&prefixed) {
            return env.get(&prefixed).filter(|v| !v.is_empty());
        }
    }
    env.get(name).filter(|v| !v.is_empty())
}

/// Python's `is_tracing_disabled`.
pub fn is_tracing_disabled(env: &Env) -> bool {
    env.get("DEEPAGENTS_CODE_LANGSMITH_TRACING")
        .is_some_and(|raw| !raw.trim().is_empty() && classify_env_bool(raw) == Some(false))
}

/// Python's `_tracing_enabled_from`.
fn tracing_enabled_from(env: &Env) -> bool {
    if is_tracing_disabled(env) {
        return false;
    }
    if TRACING_BRIDGED_ENABLE_ENV_VARS.iter().any(|var| {
        resolve_env_var_from(env, var).is_some_and(|raw| classify_env_bool(raw) == Some(true))
    }) {
        return true;
    }
    TRACING_ENABLE_ENV_VARS
        .iter()
        .filter(|var| !TRACING_BRIDGED_ENABLE_ENV_VARS.contains(var))
        .any(|var| env.get(var).is_some_and(|raw| classify_env_bool(raw) == Some(true)))
}

/// Python's `_tracing_explicitly_disabled_from`.
fn tracing_explicitly_disabled_from(env: &Env) -> bool {
    if is_tracing_disabled(env) {
        return true;
    }
    if tracing_enabled_from(env) {
        return false;
    }
    let is_off = |raw: Option<&str>| {
        raw.is_some_and(|r| !r.trim().is_empty() && classify_env_bool(r) == Some(false))
    };
    let shadow_disables = |var: &str| {
        let prefixed = format!("{ENV_PREFIX}{var}");
        match env.get(&prefixed) {
            Some(value) if value.trim().is_empty() => {
                env.get(var).is_some_and(|c| classify_env_bool(c) == Some(true))
            }
            _ => false,
        }
    };
    if TRACING_BRIDGED_ENABLE_ENV_VARS
        .iter()
        .any(|var| is_off(resolve_env_var_from(env, var)) || shadow_disables(var))
    {
        return true;
    }
    TRACING_ENABLE_ENV_VARS
        .iter()
        .filter(|var| !TRACING_BRIDGED_ENABLE_ENV_VARS.contains(var))
        .any(|var| is_off(env.get(var)))
}

fn is_sdk_default_endpoint(value: &str) -> bool {
    let cleaned = value.trim().trim_end_matches('/');
    !cleaned.is_empty() && cleaned.to_lowercase() == LANGSMITH_US_ENDPOINT.to_lowercase()
}

/// Python's `_tracing_endpoint_from` (the LangSmith profile file is not
/// read: see [`tracing_status`]).
fn tracing_endpoint_from(env: &Env) -> Option<String> {
    for var in TRACING_ENDPOINT_ENV_VARS {
        let value = env.get(var).unwrap_or_default().trim();
        if value.is_empty() {
            continue;
        }
        if is_sdk_default_endpoint(value) {
            return None;
        }
        return Some(value.to_owned());
    }
    None
}

/// Python's `_langsmith_runs_endpoint_urls_from`.
fn runs_endpoint_urls_from(env: &Env) -> Vec<String> {
    let Some(raw) = TRACING_RUNS_ENDPOINTS_ENV_VARS
        .iter()
        .find_map(|var| env.get(var).filter(|v| !v.trim().is_empty()))
    else {
        return Vec::new();
    };
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Array(items)) => items
            .iter()
            .filter_map(|item| {
                let object = item.as_object()?;
                let url = object.get("api_url")?.as_str()?;
                object.get("api_key")?.as_str()?;
                Some(url.to_owned())
            })
            .collect(),
        Ok(Value::Object(map)) => {
            map.iter().filter(|(_, key)| key.is_string()).map(|(url, _)| url.clone()).collect()
        }
        _ => Vec::new(),
    }
}

/// Python's `get_tracing_status`, from the environment commands receive
/// (both `.env` layers already applied, as Python's preview does).
///
/// The LangSmith SDK's profile file (`langsmith.client._profiles`) is a
/// Python SDK feature with no Rust counterpart, so a profile's API key or
/// endpoint is never counted.
pub fn tracing_status(env: &Env) -> TracingStatus {
    let (project, project_is_default) = ["DEEPAGENTS_CODE_LANGSMITH_PROJECT", "LANGSMITH_PROJECT"]
        .iter()
        .find_map(|name| env.get(name).filter(|v| !v.is_empty()))
        .map_or_else(|| (LANGSMITH_PROJECT_DEFAULT.to_owned(), true), |v| (v.to_owned(), false));
    let mut replicas: Vec<String> = Vec::new();
    for part in env.get("DEEPAGENTS_CODE_LANGSMITH_REPLICA_PROJECTS").unwrap_or_default().split(',')
    {
        let part = part.trim();
        if !part.is_empty() && !replicas.iter().any(|r| r == part) {
            replicas.push(part.to_owned());
        }
    }
    TracingStatus {
        enabled: tracing_enabled_from(env),
        explicitly_disabled: tracing_explicitly_disabled_from(env),
        has_credentials: TRACING_API_KEY_ENV_VARS
            .iter()
            .any(|var| resolve_env_var_from(env, var).is_some()),
        endpoint: tracing_endpoint_from(env),
        project,
        project_is_default,
        replica_project: replicas.into_iter().next(),
        runs_endpoints: runs_endpoint_urls_from(env),
    }
}

/// The parts of Python's `urlsplit` doctor reads.
struct SplitUrl {
    scheme: String,
    hostname: Option<String>,
    /// `Err` is Python's `ValueError` from `.port`.
    port: Result<Option<u32>, ()>,
}

/// Python's `urllib.parse.urlsplit`; `None` where it raises `ValueError`.
fn urlsplit(url: &str) -> Option<SplitUrl> {
    let url: String = url.chars().filter(|c| !matches!(c, '\t' | '\r' | '\n')).collect();
    let url = url.trim_start_matches(|c: char| c <= ' ');
    let (scheme, rest) = match url.split_once(':') {
        Some((scheme, rest))
            if scheme.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
                && scheme.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c)) =>
        {
            (scheme.to_lowercase(), rest)
        }
        _ => (String::new(), url),
    };
    let netloc = match rest.strip_prefix("//") {
        Some(body) => &body[..body.find(['/', '?', '#']).unwrap_or(body.len())],
        None => "",
    };
    if netloc.contains('[') != netloc.contains(']') {
        return None;
    }
    let hostinfo = netloc.rsplit_once('@').map_or(netloc, |(_, host)| host);
    let (host, port_text) = if let Some((_, bracketed)) = hostinfo.split_once('[') {
        let (host, tail) = bracketed.split_once(']').unwrap_or((bracketed, ""));
        (host, tail.split_once(':').map_or("", |(_, port)| port))
    } else {
        match hostinfo.split_once(':') {
            Some((host, port)) => (host, port),
            None => (hostinfo, ""),
        }
    };
    let hostname = (!host.is_empty()).then(|| host.to_lowercase());
    let port = if port_text.is_empty() {
        Ok(None)
    } else if port_text.chars().all(|c| c.is_ascii_digit()) {
        port_text.parse::<u32>().ok().filter(|p| *p <= 65_535).map(Some).ok_or(())
    } else {
        Err(())
    };
    Some(SplitUrl { scheme, hostname, port })
}

/// Python's `_sanitize_endpoint`.
fn sanitize_endpoint(endpoint: &str) -> String {
    let configured = || "(custom endpoint configured)".to_owned();
    let Some(parsed) = urlsplit(endpoint.trim()) else { return configured() };
    let Some(mut host) = parsed.hostname.filter(|_| !parsed.scheme.is_empty()) else {
        return configured();
    };
    if host.contains(':') && !host.starts_with('[') {
        host = format!("[{host}]");
    }
    let netloc = match parsed.port {
        Ok(Some(port)) => format!("{host}:{port}"),
        _ => host,
    };
    format!("{}://{netloc}", parsed.scheme)
}

/// Python's `is_langsmith_gateway_host`.
fn is_gateway_host(host: &str) -> bool {
    let normalized = host.trim().to_lowercase();
    let normalized = normalized.strip_suffix('.').unwrap_or(&normalized);
    normalized == LANGSMITH_GATEWAY_HOST
        || normalized.ends_with(&format!(".{LANGSMITH_GATEWAY_HOST}"))
}

/// Python's `_endpoint_gateway_state`.
fn endpoint_gateway_state(endpoint: &str) -> &'static str {
    let Some(parsed) = urlsplit(endpoint.trim()) else { return "unknown" };
    let host = parsed.hostname.unwrap_or_default();
    if host.strip_suffix('.').unwrap_or(&host).is_empty() {
        return "unknown";
    }
    if is_gateway_host(&host) { "yes" } else { "no" }
}

/// Python's `_tracing_gateway_state`.
fn tracing_gateway_state(status: &TracingStatus) -> &'static str {
    let states: Vec<&str> = status
        .endpoint
        .iter()
        .chain(&status.runs_endpoints)
        .filter(|t| !t.is_empty())
        .map(|t| endpoint_gateway_state(t))
        .collect();
    if states.is_empty() {
        "yes"
    } else if states.contains(&"no") {
        "no"
    } else if states.contains(&"unknown") {
        "unknown"
    } else {
        "yes"
    }
}

// --- Sections -------------------------------------------------------------------

/// Python's `sys.prefix` for this binary: the directory above the one holding
/// the executable (`<prefix>/bin/dcode`), as the managed-tools paths use.
fn install_prefix(ctx: &CommandContext<'_>) -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().and_then(Path::parent).map(Path::to_path_buf))
        .unwrap_or_else(|| ctx.paths.root.clone())
}

/// Python's `_commit_hash`: `git rev-parse --short HEAD` in the install
/// directory (two-second limit), `unknown` otherwise.
async fn commit_hash(path: &Path) -> String {
    let mut command = tokio::process::Command::new("git");
    command
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(path)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    match tokio::time::timeout(std::time::Duration::from_secs(2), command.output()).await {
        Ok(Ok(output)) if output.status.success() => {
            let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            if text.is_empty() { "unknown".into() } else { text }
        }
        _ => "unknown".into(),
    }
}

/// Python's `platform.system()-platform.machine()`, lowercased.
fn platform_tag() -> String {
    let system = match std::env::consts::OS {
        "windows" => "windows",
        "macos" => "darwin",
        other => other,
    };
    let machine = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => "amd64",
        ("windows", "aarch64") => "arm64",
        ("macos", "aarch64") => "arm64",
        (_, arch) => arch,
    };
    format!("{system}-{machine}")
}

/// Python's `_collect_diagnostics`.
async fn collect_diagnostics(ctx: &CommandContext<'_>) -> DiagnosticSection {
    let prefix = install_prefix(ctx);
    let path = prefix.display().to_string();
    DiagnosticSection {
        title: "Diagnostics".into(),
        items: vec![
            DiagnosticItem::new("deepagents-code", crate::cli::VERSION),
            DiagnosticItem::new("deepagents (SDK)", crate::cli::VERSION),
            DiagnosticItem::new("Commit hash", commit_hash(&prefix).await),
            DiagnosticItem::new("Python", "not applicable (Rust build)"),
            DiagnosticItem::new("Platform", platform_tag()),
            DiagnosticItem::new("Install method", crate::update::INSTALL_METHOD),
            DiagnosticItem::new("Path", path),
        ],
    }
}

/// Python's `get_last_update_check_time`.
fn last_update_check_time(cache_file: &Path) -> Option<f64> {
    let text = std::fs::read_to_string(cache_file).ok()?;
    let Ok(Value::Object(data)) = serde_json::from_str::<Value>(&text) else { return None };
    let Some(Value::Number(n)) = data.get("checked_at") else { return None };
    let f = n.as_f64()?;
    (f.is_finite() && (-62_135_596_800.0..253_402_300_800.0).contains(&f)).then_some(f)
}

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Python's `_format_latest_version` for a non-editable install.
fn format_latest_version(
    available: bool,
    latest: Option<&str>,
    checks_enabled: bool,
    checked_at: Option<f64>,
) -> String {
    if let Some(latest) = latest {
        return if available { format!("v{latest} available") } else { "up to date".into() };
    }
    if !checks_enabled {
        return "not checked (checks disabled)".into();
    }
    match checked_at {
        None => "unknown (never checked)".into(),
        Some(at) if now() - at >= crate::update::CACHE_TTL => "unknown (cache stale)".into(),
        Some(_) => "unknown (cache incomplete)".into(),
    }
}

/// Python's `_format_last_checked`.
fn format_last_checked(checked_at: Option<f64>) -> String {
    let Some(at) = checked_at else { return "never".into() };
    #[allow(clippy::cast_possible_truncation)]
    let micros = (at * 1_000_000.0).round() as i64;
    let Some(when) = chrono::DateTime::from_timestamp_micros(micros) else { return "never".into() };
    let text = crate::update::format_relative_timestamp(&when.to_rfc3339());
    if text.is_empty() { "never".into() } else { text }
}

/// Python's `_collect_updates`.
fn collect_updates(ctx: &CommandContext<'_>) -> DiagnosticSection {
    let updater = crate::update::Updater::from_context(ctx);
    let checks_enabled = updater.is_update_check_enabled();
    let checked_at = last_update_check_time(&updater.cache_file());
    let auto_updates = if updater.is_auto_update_enabled() { "enabled" } else { "disabled" };
    let (available, latest) = updater.get_cached_update_available();
    DiagnosticSection {
        title: "Updates".into(),
        items: vec![
            DiagnosticItem::new(
                "Update checks",
                if checks_enabled { "enabled" } else { "disabled" },
            ),
            DiagnosticItem::new("Auto-updates", auto_updates),
            DiagnosticItem::new(
                "Latest version",
                format_latest_version(available, latest.as_deref(), checks_enabled, checked_at),
            ),
            DiagnosticItem::new("Last checked", format_last_checked(checked_at)),
        ],
    }
}

/// Python's `_collect_tracing`.
fn collect_tracing(env: &Env) -> DiagnosticSection {
    let status = tracing_status(env);
    let creds_required = status.enabled && status.endpoint.is_none();
    let tracing_value = if status.enabled {
        "enabled"
    } else if status.explicitly_disabled {
        "disabled"
    } else {
        "not configured"
    };
    let project = if status.project.is_empty() {
        "(unset)".to_owned()
    } else if status.project_is_default {
        format!("{} (default)", status.project)
    } else {
        status.project.clone()
    };
    let mut items = vec![
        DiagnosticItem::new("Tracing", tracing_value),
        DiagnosticItem::with_ok(
            "Credentials",
            if status.has_credentials { "configured" } else { "not set" },
            status.has_credentials || !creds_required,
        ),
        DiagnosticItem::new("Project", project),
    ];
    if let Some(endpoint) = status.endpoint.as_deref().filter(|e| !e.is_empty()) {
        items.push(DiagnosticItem::new("Endpoint", sanitize_endpoint(endpoint)));
    }
    if status.enabled {
        items.push(DiagnosticItem::new("Gateway", tracing_gateway_state(&status)));
    }
    if let Some(replica) = &status.replica_project {
        items.push(DiagnosticItem::new("Replica project", replica.clone()));
    }
    DiagnosticSection { title: "Tracing".into(), items }
}

/// Python's `PathState` from `classify_path`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PathState {
    Exists,
    Missing,
    Unreadable,
}

fn classify_path(path: &Path) -> PathState {
    match std::fs::metadata(path) {
        Ok(_) => PathState::Exists,
        Err(err)
            if err.kind() == std::io::ErrorKind::NotFound
                || err.kind() == std::io::ErrorKind::NotADirectory =>
        {
            PathState::Missing
        }
        Err(err) if cfg!(windows) && err.raw_os_error() == Some(3) => PathState::Missing,
        Err(_) => PathState::Unreadable,
    }
}

/// Python's `_path_status`.
fn path_status(label: &str, path: &Path) -> DiagnosticItem {
    let state = classify_path(path);
    let suffix = match state {
        PathState::Exists => "exists",
        PathState::Missing => "not created",
        PathState::Unreadable => "unreadable",
    };
    DiagnosticItem::with_ok(
        label,
        format!("{} ({suffix})", path.display()),
        state != PathState::Unreadable,
    )
}

/// Python's `os.access(path, W_OK | X_OK)` for a directory.
fn dir_is_writable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        rustix::fs::access(path, rustix::fs::Access::WRITE_OK | rustix::fs::Access::EXEC_OK).is_ok()
    }
    #[cfg(not(unix))]
    {
        // Python's Windows `os.access` reports only the read-only attribute.
        std::fs::metadata(path).is_ok_and(|m| !m.permissions().readonly())
    }
}

/// Python's `_writable_path_status`.
fn writable_path_status(label: &str, path: &Path) -> DiagnosticItem {
    if classify_path(path) != PathState::Exists {
        return path_status(label, path);
    }
    if dir_is_writable(path) {
        return DiagnosticItem::new(label, format!("{} (exists)", path.display()));
    }
    DiagnosticItem::with_ok(
        label,
        format!("{} (exists but is not writable - the profile fallback is used)", path.display()),
        false,
    )
}

/// Python's installation `locks_dir`.
fn installation_locks_dir(prefix: &Path) -> PathBuf {
    let parent = prefix.parent().unwrap_or(prefix);
    let grandparent = parent.parent().unwrap_or(parent);
    let name =
        |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    grandparent.join(format!(".{}.{}.deepagents-code-locks", name(parent), name(prefix)))
}

/// Python's `_fallback_location_items`.
fn fallback_location_items(ctx: &CommandContext<'_>) -> Vec<DiagnosticItem> {
    let installer = crate::tools_cmd::ripgrep::Installer::for_installation(ctx.paths, ctx.env);
    let prefix = install_prefix(ctx);
    let fallback_locks = ctx.paths.state_dir().join("locks");
    let mut items = vec![
        writable_path_status("Managed binaries", &installer.bin_dir),
        writable_path_status("Update locks", &installation_locks_dir(&prefix)),
    ];
    for (label, fallback) in [
        ("Managed binaries (profile)", &installer.fallback_bin_dir),
        ("Update locks (profile)", &fallback_locks),
    ] {
        if classify_path(fallback) == PathState::Exists {
            items.push(path_status(label, fallback));
        }
    }
    let rg_path = installer.managed_rg_path();
    if classify_path(&rg_path) == PathState::Exists {
        items.push(DiagnosticItem::new("Managed ripgrep", rg_path.display().to_string()));
    }
    items
}

/// Python's `_managed_config_row`.
async fn managed_config_item(ctx: &CommandContext<'_>) -> DiagnosticItem {
    let snapshot = load_managed_snapshot().await;
    let health = managed_snapshot_health(&snapshot, ctx.env, ctx.cwd);
    let status = &snapshot.status;
    let path =
        status.path.as_ref().map_or_else(|| "(unknown)".to_owned(), |p| p.display().to_string());
    let location = match &status.remote_source {
        Some(source) => format!("{path} -> {source}"),
        None => path,
    };
    let suffix = status.health.value().to_lowercase();
    let mut detail = status.detail.as_ref().map(|d| format!(" - {d}")).unwrap_or_default();
    let mut hint = if status.usable() {
        ""
    } else if status.remote_source.is_some() {
        if status.health == ProviderHealth::Corrupt {
            "; ask your administrator to repair the published document"
        } else {
            "; ask your administrator to verify that the managed-config source is reachable"
        }
    } else {
        "; ask your administrator to repair or remove it"
    };
    if !health.violations.is_empty() {
        detail.push_str(&format!(" - rejects {}", health.violations.join(", ")));
        hint = "; ask your administrator to correct the value";
    }
    if !health.rejections.is_empty() {
        detail.push_str(&format!(" - ignores {}", health.rejections.join(", ")));
    }
    DiagnosticItem::with_ok(
        "Managed config",
        format!("{location} ({suffix}){detail}{hint}"),
        health.ok(),
    )
}

/// Python's `_user_config_diagnostic`.
fn user_config_item(ctx: &CommandContext<'_>) -> DiagnosticItem {
    let path = ctx.paths.config_file();
    let status = load_toml_file("config.toml", &path).status;
    let suffix = match status.health {
        ProviderHealth::Ok => "exists".to_owned(),
        ProviderHealth::Missing => "not created".to_owned(),
        other => other.value().to_lowercase(),
    };
    let detail = status.detail.as_ref().map(|d| format!(" - {d}")).unwrap_or_default();
    let hint = if status.usable() { "" } else { "; every option in it falls back to its default" };
    DiagnosticItem::with_ok(
        "Config file",
        format!("{} ({suffix}){detail}{hint}", path.display()),
        status.usable(),
    )
}

/// Python's `_collect_configuration`.
async fn collect_configuration(ctx: &CommandContext<'_>) -> DiagnosticSection {
    let mut items = vec![
        path_status("Data directory", &ctx.paths.root),
        managed_config_item(ctx).await,
        user_config_item(ctx),
    ];
    items.extend(fallback_location_items(ctx));
    if ctx.paths.launch_home.is_none() {
        items.push(DiagnosticItem::with_ok(
            "Profile safety check",
            "skipped - the home directory could not be resolved, so DEEPAGENTS_HOME was not checked against it. \
             Set $HOME.",
            false,
        ));
    }
    if !ctx.paths.uses_default_profile {
        items.push(DiagnosticItem::new(
            "Profile",
            format!("{} (configured)", ctx.paths.root.display()),
        ));
    }
    DiagnosticSection { title: "Configuration".into(), items }
}

/// Every diagnostic section in display order, Python's `collect_sections`.
pub async fn collect_sections(ctx: &CommandContext<'_>) -> Vec<DiagnosticSection> {
    vec![
        collect_diagnostics(ctx).await,
        collect_updates(ctx),
        collect_tracing(ctx.env),
        collect_configuration(ctx).await,
    ]
}

/// Python's `_render_text` without colours.
fn render_text(ctx: &CommandContext<'_>, out: &mut dyn Write, sections: &[DiagnosticSection]) {
    let width = rich_width(ctx.env);
    let unicode = ctx.glyphs.checkmark == UNICODE_GLYPHS.checkmark;
    let (tee, corner) = if unicode { ("├", "└") } else { ("|-", "`-") };
    let _ = writeln!(out);
    for section in sections {
        let glyph = if section.ok() { ctx.glyphs.checkmark } else { ctx.glyphs.warning };
        console_print(out, &format!("  {} {glyph}", section.title), width);
        for (index, item) in section.items.iter().enumerate() {
            let connector = if index + 1 == section.items.len() { corner } else { tee };
            console_print(out, &format!("  {connector} {}: {}", item.label, item.value), width);
        }
        let _ = writeln!(out);
    }
    console_print(
        out,
        "  Tip: Run `dcode config` or `dcode config get <key>` to drill into config details.",
        width,
    );
    console_print(
        out,
        "       Run `dcode --version` (or `dcode -v`) for dependency versions.",
        width,
    );
    let _ = writeln!(out);
}

/// Runs `dcode doctor`, Python's `run_doctor_command`: `0` when every
/// section is healthy, `1` otherwise.
pub async fn run_doctor_command(ctx: &CommandContext<'_>, io: &mut Io) -> i32 {
    let sections = collect_sections(ctx).await;
    let healthy = sections.iter().all(DiagnosticSection::ok);
    if ctx.json_output {
        let data = json!({
            "healthy": healthy,
            "sections": sections
                .iter()
                .map(|section| json!({
                    "title": section.title,
                    "ok": section.ok(),
                    "items": section
                        .items
                        .iter()
                        .map(|item| json!({ "label": item.label, "value": item.value, "ok": item.ok }))
                        .collect::<Vec<_>>(),
                }))
                .collect::<Vec<_>>(),
        });
        let _ = write_json(&mut *io.stdout, "doctor", data);
    } else {
        render_text(ctx, &mut *io.stdout, &sections);
    }
    i32::from(!healthy)
}
