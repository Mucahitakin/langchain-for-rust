//! Managed (administrator) policy: where `managed_config.toml` lives, how it
//! is read (locally or from a remote HTTPS descriptor), and whether it can
//! be enforced. Python's `configuration/paths.py`, `service.py` and the
//! remote provider of `providers.py`.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use super::resolve::{
    ProviderHealth, ProviderResult, ProviderStatus, TomlSnapshot, load_toml_file, toml_tier_result,
};
use super::value::{PyValue, parse_toml};
use super::{OPTIONS, OptionKind, RECURSION_LIMIT_CEILING, RECURSION_LIMIT_FLOOR, get_option};
use crate::env::Env;

/// Python's `MANAGED_SOURCE`.
pub const MANAGED_SOURCE: &str = "managed config";

const PROGRAM_DATA_DEFAULT: &str = "C:/ProgramData";

/// Python's `REMOTE_MANAGED_CONFIG_MAX_BYTES`.
const REMOTE_MAX_BYTES: usize = 1024 * 1024;
/// Python's `REMOTE_MANAGED_CONFIG_TIMEOUT_SECONDS`.
const REMOTE_TIMEOUT_SECONDS: u64 = 5;
/// Python's `REMOTE_SOURCE_MAX_CHARS`.
const REMOTE_SOURCE_MAX_CHARS: usize = 2048;
const TIMED_OUT_DETAIL: &str = "remote source timed out";

/// Python's `MANAGED_TABLE_PATHS`.
pub const MANAGED_TABLE_PATHS: [&[&str]; 8] = [
    &["themes"],
    &["ui", "terminal_themes"],
    &["models", "providers"],
    &["async_subagents"],
    &["sandboxes", "providers"],
    &["threads", "columns"],
    &["effort"],
    &["effort", "by_model"],
];

/// Python's `ENFORCED_MANAGED_KEYS`.
pub const ENFORCED_MANAGED_KEYS: [&str; 14] = [
    "interpreter.enable_interpreter",
    "interpreter.ptc",
    "interpreter.ptc_acknowledge_unsafe",
    "models.allowed",
    "models.auto_classifier",
    "runtime.recursion_limit",
    "threads.max_resume_age",
    "threads.resume_after",
    "sandboxes.default",
    "shell.allow_list",
    "skills.extra_allowed_dirs",
    "startup.mode",
    "startup.yolo_switcher",
    "tracing.langsmith_redact",
];

thread_local! {
    static PATH_OVERRIDE: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
}

/// Points the managed-config lookup of the current thread at `path` (or
/// restores the operating-system location with `None`).
///
/// Python reads only the fixed, administrator-owned location and offers no
/// override outside its own tests; this exists so tests can exercise
/// managed policy without writing to `/etc` or `ProgramData`. It is
/// thread-local on purpose, so it can never redirect another command.
pub fn set_managed_config_path_override(path: Option<PathBuf>) {
    PATH_OVERRIDE.with(|cell| *cell.borrow_mut() = path);
}

/// Where managed policy is read from, Python's `ResolvedManagedPath`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedManagedPath {
    /// The path.
    pub path: PathBuf,
    /// Why the path is a guess, or `None` when it is authoritative.
    pub fallback: Option<String>,
}

#[cfg(windows)]
fn program_data_from_registry() -> (Option<String>, Option<String>) {
    let key = windows_registry::LOCAL_MACHINE
        .open(r"SOFTWARE\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders");
    let value = key.and_then(|key| key.get_string("Common AppData"));
    match value {
        Ok(value) if !value.is_empty() => (Some(value), None),
        Ok(_) => (
            None,
            Some(format!(
                "registry ProgramData value is unusable; looked under {PROGRAM_DATA_DEFAULT}"
            )),
        ),
        Err(err) => {
            let code = err.code().0 & 0xFFFF;
            let name = match code {
                2 | 3 => "FileNotFoundError",
                5 => "PermissionError",
                _ => "OSError",
            };
            (
                None,
                Some(format!(
                    "ProgramData could not be read from the registry ({name}); looked under {PROGRAM_DATA_DEFAULT}"
                )),
            )
        }
    }
}

/// Python's `resolve_managed_path`: `/Library/Application Support/dcode` on
/// macOS, the registry's ProgramData `\dcode` on Windows (never the
/// user-settable `%ProgramData%`), `/etc/dcode` elsewhere.
pub fn resolve_managed_path() -> ResolvedManagedPath {
    if let Some(path) = PATH_OVERRIDE.with(|cell| cell.borrow().clone()) {
        return ResolvedManagedPath { path, fallback: None };
    }
    #[cfg(windows)]
    {
        let (value, fallback) = program_data_from_registry();
        let root = value.unwrap_or_else(|| PROGRAM_DATA_DEFAULT.replace('/', "\\"));
        ResolvedManagedPath {
            path: PathBuf::from(root).join("dcode").join("managed_config.toml"),
            fallback,
        }
    }
    #[cfg(target_os = "macos")]
    {
        ResolvedManagedPath {
            path: PathBuf::from("/Library/Application Support/dcode/managed_config.toml"),
            fallback: None,
        }
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        ResolvedManagedPath {
            path: PathBuf::from("/etc/dcode/managed_config.toml"),
            fallback: None,
        }
    }
}

/// Python's `managed_config_path`.
pub fn managed_config_path() -> PathBuf {
    resolve_managed_path().path
}

fn corrupt(path: Option<PathBuf>, detail: &str, source: Option<String>) -> TomlSnapshot {
    TomlSnapshot {
        data: PyValue::Dict(Vec::new()),
        status: ProviderStatus {
            detail: Some(detail.to_owned()),
            remote_source: source,
            ..ProviderStatus::new(MANAGED_SOURCE, path, ProviderHealth::Corrupt)
        },
    }
}

fn unreadable(path: Option<PathBuf>, detail: &str, source: String) -> TomlSnapshot {
    TomlSnapshot {
        data: PyValue::Dict(Vec::new()),
        status: ProviderStatus {
            detail: Some(detail.to_owned()),
            remote_source: Some(source),
            ..ProviderStatus::new(MANAGED_SOURCE, path, ProviderHealth::Unreadable)
        },
    }
}

/// Python's `_validate_remote_source_url`.
///
/// # Errors
///
/// The reason the source is refused.
pub fn validate_remote_source_url(source: &str) -> Result<String, String> {
    if source.chars().count() > REMOTE_SOURCE_MAX_CHARS {
        return Err("remote source is too long".into());
    }
    if source.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("remote source must not contain whitespace or control characters".into());
    }
    let (scheme, rest) = match source.split_once(':') {
        Some((scheme, rest))
            if !scheme.is_empty()
                && scheme.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
                && scheme.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c)) =>
        {
            (scheme.to_lowercase(), rest)
        }
        _ => (String::new(), source),
    };
    let (netloc, after) = match rest.strip_prefix("//") {
        Some(body) => {
            let end = body.find(['/', '?', '#']).unwrap_or(body.len());
            (Some(&body[..end]), &body[end..])
        }
        None => (None, rest),
    };
    if let Some(netloc) = netloc {
        let bracketed_open = netloc.contains('[');
        let bracketed_close = netloc.contains(']');
        if bracketed_open != bracketed_close {
            return Err("remote source is not a valid URL".into());
        }
    }
    if !source.is_ascii() {
        return Err("remote source must contain only ASCII URI characters".into());
    }
    let (path_and_query, fragment) = match after.split_once('#') {
        Some((before, fragment)) => (before, fragment),
        None => (after, ""),
    };
    let (path, query) = match path_and_query.split_once('?') {
        Some((path, query)) => (path, query),
        None => (path_and_query, ""),
    };
    let netloc = netloc.unwrap_or("");
    let (userinfo, hostport) = match netloc.rsplit_once('@') {
        Some((user, host)) => (Some(user), host),
        None => (None, netloc),
    };
    let (host, port) = if let Some(inner) = hostport.strip_prefix('[') {
        let (host, tail) = inner.split_once(']').unwrap_or((inner, ""));
        (host.to_owned(), tail.strip_prefix(':'))
    } else {
        match hostport.split_once(':') {
            Some((host, port)) => (host.to_owned(), Some(port)),
            None => (hostport.to_owned(), None),
        }
    };
    let host = host.to_lowercase();
    if scheme != "https" || host.is_empty() {
        return Err("remote source must be an absolute HTTPS URL".into());
    }
    if userinfo.is_some() {
        return Err("remote source must not contain credentials".into());
    }
    if !query.is_empty() || !fragment.is_empty() {
        return Err("remote source must not contain a query string or fragment".into());
    }
    let port = match port.filter(|p| !p.is_empty()) {
        None => None,
        Some(raw) => match raw.parse::<u32>() {
            Ok(value) if raw.bytes().all(|b| b.is_ascii_digit()) && value <= 65_535 => Some(value),
            _ => return Err("remote source has an invalid port".into()),
        },
    };
    let host = host.trim_end_matches('.');
    let mut netloc = if host.contains(':') { format!("[{host}]") } else { host.to_owned() };
    if let Some(port) = port {
        netloc = format!("{netloc}:{port}");
    }
    Ok(format!("https://{netloc}{path}"))
}

fn error_name(err: &reqwest::Error) -> &'static str {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(current) = source {
        if let Some(io) = current.downcast_ref::<std::io::Error>() {
            return match io.kind() {
                std::io::ErrorKind::ConnectionRefused => "ConnectionRefusedError",
                std::io::ErrorKind::ConnectionReset => "ConnectionResetError",
                std::io::ErrorKind::ConnectionAborted => "ConnectionAbortedError",
                _ => "OSError",
            };
        }
        source = current.source();
    }
    if err.is_connect() { "OSError" } else { "URLError" }
}

/// Python's `RemoteTomlProvider.load`.
async fn load_remote(raw_source: &str, path: Option<PathBuf>) -> TomlSnapshot {
    let source = match validate_remote_source_url(raw_source) {
        Ok(source) => source,
        Err(reason) => return corrupt(path, &reason, None),
    };
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(REMOTE_TIMEOUT_SECONDS))
        .build();
    let Ok(client) = client else {
        return unreadable(path, "remote source could not be read (OSError)", source);
    };
    let response = match client.get(&source).header("Accept", "application/toml").send().await {
        Ok(response) => response,
        Err(err) if err.is_timeout() => return unreadable(path, TIMED_OUT_DETAIL, source),
        Err(err) => {
            return unreadable(
                path,
                &format!("remote source could not be read ({})", error_name(&err)),
                source,
            );
        }
    };
    let status = response.status().as_u16();
    if status != 200 {
        let detail = if [301, 302, 303, 307, 308].contains(&status) {
            format!("remote source refused a redirect (HTTP {status})")
        } else {
            format!("remote source returned HTTP {status}")
        };
        return unreadable(path, &detail, source);
    }
    let header =
        |name: &str| response.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_owned);
    let encoding = header("content-encoding").unwrap_or_default().trim().to_lowercase();
    if !encoding.is_empty() && encoding != "identity" {
        return unreadable(path, "remote source sent a compressed body", source);
    }
    if let Some(content_type) = header("content-type") {
        let media = content_type.split(';').next().unwrap_or("").trim().to_lowercase();
        if !media.is_empty()
            && !["application/toml", "text/plain", "application/octet-stream"]
                .contains(&media.as_str())
        {
            let safe: String =
                media.chars().filter(|c| c.is_ascii() && !c.is_ascii_control()).take(64).collect();
            return unreadable(
                path,
                &format!("remote source returned {}, not TOML", crate::paths::py_repr(&safe)),
                source,
            );
        }
    }
    if response.content_length().is_some_and(|len| len > REMOTE_MAX_BYTES as u64) {
        return corrupt(path, "remote source response exceeds the size limit", Some(source));
    }
    let mut response = response;
    let mut payload: Vec<u8> = Vec::new();
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                payload.extend_from_slice(&chunk);
                if payload.len() > REMOTE_MAX_BYTES {
                    return corrupt(
                        path,
                        "remote source response exceeds the size limit",
                        Some(source),
                    );
                }
            }
            Ok(None) => break,
            Err(err) if err.is_timeout() => return unreadable(path, TIMED_OUT_DETAIL, source),
            Err(err) => {
                return unreadable(
                    path,
                    &format!("remote source could not be read ({})", error_name(&err)),
                    source,
                );
            }
        }
    }
    let Ok(text) = String::from_utf8(payload) else {
        return corrupt(path, "remote source is not UTF-8", Some(source));
    };
    let Ok(data) = parse_toml(&text) else {
        return corrupt(path, "remote source contains invalid TOML", Some(source));
    };
    if data.as_dict().is_none_or(<[_]>::is_empty) {
        return corrupt(path, "remote source declared no policy", Some(source));
    }
    if data.get("managed_config").is_some() {
        return corrupt(path, "remote policy must not declare [managed_config]", Some(source));
    }
    TomlSnapshot {
        data,
        status: ProviderStatus {
            remote_source: Some(source),
            ..ProviderStatus::new(MANAGED_SOURCE, path, ProviderHealth::Ok)
        },
    }
}

/// Python's `_remote_managed_snapshot`.
async fn remote_managed_snapshot(snapshot: TomlSnapshot) -> TomlSnapshot {
    if !snapshot.status.usable() {
        return snapshot;
    }
    let Some(descriptor) = snapshot.data.get("managed_config") else { return snapshot };
    let path = snapshot.status.path.clone();
    let only_source = descriptor.as_dict().is_some_and(|d| d.len() == 1 && d[0].0 == "source");
    if !only_source {
        return corrupt(path, "[managed_config] must contain only a string source", None);
    }
    if snapshot.table().len() != 1 {
        return corrupt(path, "remote descriptor cannot contain local policy keys", None);
    }
    match descriptor.get("source") {
        Some(PyValue::Str(source)) if !source.trim().is_empty() => {
            load_remote(source.trim(), path).await
        }
        _ => corrupt(path, "[managed_config].source must be a non-empty string", None),
    }
}

/// Reads managed policy afresh, Python's `get_managed_snapshot(refresh=True)`
/// (`_load_managed`): the local file, or the remote document a local
/// `[managed_config].source` descriptor names. A missing file at a guessed
/// path is `INDETERMINATE`, not `MISSING`.
pub async fn load_managed_snapshot() -> TomlSnapshot {
    let resolved = resolve_managed_path();
    let snapshot = load_toml_file(MANAGED_SOURCE, &resolved.path);
    match resolved.fallback {
        Some(fallback) if snapshot.status.health == ProviderHealth::Missing => TomlSnapshot {
            data: snapshot.data,
            status: ProviderStatus {
                health: ProviderHealth::Indeterminate,
                detail: Some(fallback),
                ..snapshot.status
            },
        },
        _ => remote_managed_snapshot(snapshot).await,
    }
}

/// Python's `managed_declaration`: `Some(true)` declared, `Some(false)`
/// shadowed by a non-table ancestor, `None` when nothing is written.
fn managed_declaration(data: &PyValue, keys: &[&str]) -> Option<bool> {
    let (leaf, parents) = keys.split_last()?;
    let mut node = data;
    for part in parents {
        if !node.is_dict() {
            return Some(false);
        }
        node = node.get(part)?;
    }
    if !node.is_dict() {
        return Some(false);
    }
    node.get(leaf).map(|_| true)
}

fn managed_table_paths() -> BTreeSet<Vec<&'static str>> {
    let mut paths: BTreeSet<Vec<&'static str>> =
        MANAGED_TABLE_PATHS.iter().map(|p| p.to_vec()).collect();
    for option in &OPTIONS {
        if let Some(keys) = option.toml_keys {
            for depth in 1..keys.len() {
                paths.insert(keys[..depth].to_vec());
            }
        }
    }
    paths
}

/// Python's `managed_section_shape_violations`.
fn section_shape_violations(data: &PyValue) -> Vec<String> {
    let mut violations = Vec::new();
    'paths: for path in managed_table_paths() {
        let mut node = data;
        for part in &path {
            match node.as_dict().and_then(|_| node.get(part)) {
                Some(child) => node = child,
                None => continue 'paths,
            }
        }
        if !node.is_dict() {
            violations.push(path.join("."));
        }
    }
    violations.sort();
    violations
}

/// Python's `managed_policy_violations`: managed keys that cannot be
/// enforced, sorted.
pub fn managed_policy_violations(data: &PyValue, env: &Env, cwd: &Path) -> Vec<String> {
    if data.as_dict().is_none_or(<[_]>::is_empty) {
        return Vec::new();
    }
    let mut violations = section_shape_violations(data);
    let tier = |option| toml_tier_result(option, data, MANAGED_SOURCE, env, cwd);
    for key in ENFORCED_MANAGED_KEYS {
        let Some(option) = get_option(key) else { continue };
        match tier(option) {
            ProviderResult::Invalid(_) => violations.push(key.to_owned()),
            ProviderResult::Found(value) => {
                let valid = matches!(value, PyValue::Int(i) if (RECURSION_LIMIT_FLOOR..=RECURSION_LIMIT_CEILING).contains(&i));
                if key == "runtime.recursion_limit" && !valid {
                    violations.push(key.to_owned());
                }
            }
            ProviderResult::Unset => {}
        }
    }
    if let Some(allowed_option) = get_option("models.allowed")
        && managed_declaration(data, allowed_option.toml_keys.unwrap_or(&[])) == Some(true)
        && let ProviderResult::Found(PyValue::Tuple(entries)) = tier(allowed_option)
    {
        let allowed: Vec<&str> = entries.iter().filter_map(PyValue::as_str).collect();
        if let Some(models) = data.get("models").filter(|m| m.is_dict()) {
            for field in ["default", "recent", "auto_classifier"] {
                let Some(candidate) = models.get(field).and_then(PyValue::as_str) else { continue };
                let normalized = candidate.trim();
                if normalized.is_empty() {
                    continue;
                }
                let (provider, has_separator) = match normalized.split_once(':') {
                    Some((provider, _)) => (provider, true),
                    None => (normalized, false),
                };
                if !allowed.contains(&normalized)
                    && (!has_separator || !allowed.contains(&format!("{provider}:*").as_str()))
                {
                    violations.push(format!("models.{field}"));
                }
            }
        }
    }
    violations.sort();
    violations.dedup();
    violations
}

/// Python's `managed_rejections`: declared, non-structured managed values
/// that cannot be read (they fall through to lower tiers), sorted.
pub fn managed_rejections(data: &PyValue, env: &Env, cwd: &Path) -> Vec<String> {
    if data.as_dict().is_none_or(<[_]>::is_empty) {
        return Vec::new();
    }
    let mut rejected: Vec<String> = OPTIONS
        .iter()
        .filter(|option| option.kind != OptionKind::Structured)
        .filter(|option| {
            option.toml_keys.is_some_and(|keys| managed_declaration(data, keys) == Some(true))
        })
        .filter(|option| {
            matches!(
                toml_tier_result(option, data, MANAGED_SOURCE, env, cwd),
                ProviderResult::Invalid(_)
            )
        })
        .map(|option| option.key.to_owned())
        .collect();
    rejected.sort();
    rejected
}

/// Provider health and enforceability of one managed snapshot, Python's
/// `ManagedHealth`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedHealth {
    /// The snapshot's status.
    pub status: ProviderStatus,
    /// Keys that stop a launch.
    pub violations: Vec<String>,
    /// Keys whose declared value is ignored.
    pub rejections: Vec<String>,
}

impl ManagedHealth {
    /// Python's `ok`: readable and enforceable.
    pub fn ok(&self) -> bool {
        self.status.usable() && self.violations.is_empty()
    }
}

/// Python's `managed_snapshot_health`.
pub fn managed_snapshot_health(snapshot: &TomlSnapshot, env: &Env, cwd: &Path) -> ManagedHealth {
    if !snapshot.status.usable() {
        return ManagedHealth {
            status: snapshot.status.clone(),
            violations: Vec::new(),
            rejections: Vec::new(),
        };
    }
    let violations = managed_policy_violations(&snapshot.data, env, cwd);
    let rejections = managed_rejections(&snapshot.data, env, cwd)
        .into_iter()
        .filter(|key| !violations.contains(key))
        .collect();
    ManagedHealth { status: snapshot.status.clone(), violations, rejections }
}
