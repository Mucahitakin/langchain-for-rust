//! `dcode update`, `install` and `uninstall`, the main-parser flags
//! `--update`, `--prerelease`, `--auto-update`, `--install`, `--uninstall`,
//! the startup auto-update and the exit update banner: Python's
//! `deepagents_code.update_check`, `client/commands/extras.py` and the
//! update paths of `main.py`.
//!
//! The release source is Python's: the PyPI JSON API of `deepagents-code`
//! (`latest_version.json` cache, 24 h TTL, `update_state.json` throttling,
//! PEP 440 comparison). This binary is not a `uv tool` or Homebrew install,
//! so it is always Python's `"other"` install method: every upgrade and
//! extra install or removal takes Python's refusal path for that method,
//! with Python's messages and exit codes. The one addition is `install` of
//! an extra this build already contains (the sandbox providers and the
//! compiled-in model providers), which reports that instead of refusing.

use std::cmp::Ordering;
use std::fmt;
use std::fs::File;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use crate::cli::{Stdin, VERSION};
use crate::commands::CommandContext;
use crate::env::Env;
use crate::paths::{Paths, py_repr};
use crate::stream::Io;

/// PyPI JSON API endpoint for version checks, Python's `PYPI_URL`.
pub const PYPI_URL: &str = "https://pypi.org/pypi/deepagents-code/json";
/// Seconds before cached version data is stale, Python's `CACHE_TTL`.
pub const CACHE_TTL: f64 = 86_400.0;
/// Installed-version age (days) before notices call it out.
pub const INSTALLED_AGE_NOTICE_DAYS: i64 = 7;
/// Python's `INSTALLED_STALE_NOTICE_DAYS`: the installed release's age, in
/// days, from which the stale-install header shows.
pub const INSTALLED_STALE_NOTICE_DAYS: i64 = 7;
/// Python's `FALLBACK_UPGRADE_COMMAND`.
pub const FALLBACK_UPGRADE_COMMAND: &str = "uv tool install -U deepagents-code";
/// Python's `_UV_PRERELEASE_UPGRADE_COMMAND`.
pub const UV_PRERELEASE_UPGRADE_COMMAND: &str =
    "uv tool install -U deepagents-code --prerelease allow";
/// Python's `_PRERELEASE_UNSUPPORTED_MESSAGE`.
pub const PRERELEASE_UNSUPPORTED_MESSAGE: &str = "Pre-release updates aren't supported for this \
     install. Reinstall with pre-releases enabled:\n  curl -LsSf https://langch.in/dcode | \
     DEEPAGENTS_CODE_PRERELEASE=\"allow\" bash";
/// Python's `INSTALL_SCRIPT_COMMAND`.
pub const INSTALL_SCRIPT_COMMAND: &str = "curl -LsSf https://langch.in/dcode | bash";
/// Python's `STARTUP_AUTO_UPDATE_FAILURE_COOLDOWN`.
pub const STARTUP_AUTO_UPDATE_FAILURE_COOLDOWN: f64 = CACHE_TTL;
/// Python's `RESUME_AUTO_UPDATE_GRACE_PERIOD`.
pub const RESUME_AUTO_UPDATE_GRACE_PERIOD: f64 = 7.0 * 24.0 * 60.0 * 60.0;
/// Python's `UPDATE_LOG_RETENTION_DAYS`.
pub const UPDATE_LOG_RETENTION_DAYS: u64 = 14;
/// Python's `UPDATE_LOG_MAX_FILES`.
pub const UPDATE_LOG_MAX_FILES: usize = 10;

const AUTO_UPDATE_ENV: &str = "DEEPAGENTS_CODE_AUTO_UPDATE";
const NO_UPDATE_CHECK_ENV: &str = "DEEPAGENTS_CODE_NO_UPDATE_CHECK";
const DEBUG_UPDATE_ENV: &str = "DEEPAGENTS_CODE_DEBUG_UPDATE";
const RELEASE_PRERELEASE_PINS_KEY: &str = "release_prerelease_pins";
const FAILED_VERSION_KEY: &str = "startup_auto_update_failed_version";
const FAILED_AT_KEY: &str = "startup_auto_update_failed_at";
const DEFERRED_KEY: &str = "startup_auto_update_deferred";
const RESUME_DEFERRED_AT_KEY: &str = "resume_auto_update_deferred_at";
const UNPERSISTED_FAILURE_NOTE: &str = "\nNote: this failure could not be recorded, so dcode \
     will retry this update on the next launch until the state directory becomes writable.";
const UNSUPPORTED_UPGRADE: &str = "Unsupported install method detected — cannot auto-update \
     without knowing which environment provides `dcode`. Reinstall with `uv tool install -U \
     deepagents-code` or upgrade with the package manager originally used for this install.";

/// Python's `MODEL_PROVIDER_EXTRAS`.
pub const MODEL_PROVIDER_EXTRAS: [&str; 21] = [
    "anthropic",
    "baseten",
    "bedrock",
    "cohere",
    "deepseek",
    "fireworks",
    "google-genai",
    "groq",
    "huggingface",
    "ibm",
    "litellm",
    "meta",
    "mistralai",
    "nvidia",
    "ollama",
    "openai",
    "openrouter",
    "perplexity",
    "together",
    "vertex",
    "xai",
];
/// Python's `SANDBOX_EXTRAS`.
pub const SANDBOX_EXTRAS: [&str; 6] =
    ["agentcore", "daytona", "modal", "openshell", "runloop", "vercel"];
/// Python's `STANDALONE_EXTRAS`.
pub const STANDALONE_EXTRAS: [&str; 2] = ["media", "quickjs"];
/// Extras whose packages this Rust build already contains: every sandbox
/// provider, the model providers compiled into `langchain`, and the
/// `all-sandboxes` composite.
pub const BUILT_IN_EXTRAS: [&str; 17] = [
    "agentcore",
    "all-sandboxes",
    "anthropic",
    "cohere",
    "daytona",
    "deepseek",
    "google-genai",
    "groq",
    "mistralai",
    "modal",
    "ollama",
    "openai",
    "openrouter",
    "openshell",
    "runloop",
    "vercel",
    "xai",
];

/// Python's `KNOWN_EXTRAS`, sorted.
pub fn known_extras() -> Vec<&'static str> {
    let mut all: Vec<&str> = MODEL_PROVIDER_EXTRAS
        .iter()
        .chain(&SANDBOX_EXTRAS)
        .chain(&STANDALONE_EXTRAS)
        .copied()
        .collect();
    all.sort_unstable();
    all.dedup();
    all
}

// ---------------------------------------------------------------------------
// PEP 440
// ---------------------------------------------------------------------------

/// One segment of a local version label.
#[derive(Debug, Clone, PartialEq, Eq)]
enum LocalPart {
    Num(u64),
    Text(String),
}

/// A PEP 440 version, `packaging.version.Version`: parsing, normalization
/// (`str()`), ordering and `is_prerelease`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Version {
    epoch: u64,
    release: Vec<u64>,
    pre: Option<(String, u64)>,
    post: Option<u64>,
    dev: Option<u64>,
    local: Option<Vec<LocalPart>>,
}

struct Cursor<'a> {
    s: &'a [u8],
    i: usize,
}

impl Cursor<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn number(&mut self) -> Option<u64> {
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        if start == self.i {
            return None;
        }
        std::str::from_utf8(&self.s[start..self.i]).ok()?.parse().ok()
    }
    fn sep(&mut self) -> bool {
        if matches!(self.peek(), Some(b'-' | b'_' | b'.')) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn word(&mut self, words: &[&str]) -> Option<String> {
        for w in words {
            if self.s[self.i..].starts_with(w.as_bytes()) {
                self.i += w.len();
                return Some((*w).to_owned());
            }
        }
        None
    }
}

impl Version {
    /// Parses a version as `packaging` does (surrounding whitespace and case
    /// ignored); `None` for `InvalidVersion`.
    pub fn parse(text: &str) -> Option<Self> {
        let lowered = text.trim().to_ascii_lowercase();
        let mut c = Cursor { s: lowered.as_bytes(), i: 0 };
        if c.peek() == Some(b'v') {
            c.i += 1;
        }
        let mut epoch = 0;
        let save = c.i;
        if let Some(n) = c.number() {
            if c.peek() == Some(b'!') {
                c.i += 1;
                epoch = n;
            } else {
                c.i = save;
            }
        }
        let mut release = vec![c.number()?];
        loop {
            let save = c.i;
            if c.peek() == Some(b'.') {
                c.i += 1;
                if let Some(n) = c.number() {
                    release.push(n);
                    continue;
                }
            }
            c.i = save;
            break;
        }
        // Pre-release.
        let mut pre = None;
        let save = c.i;
        c.sep();
        if let Some(word) = c.word(&["alpha", "a", "beta", "b", "preview", "pre", "c", "rc"]) {
            let letter = match word.as_str() {
                "alpha" | "a" => "a",
                "beta" | "b" => "b",
                _ => "rc",
            };
            let after = c.i;
            c.sep();
            let n = match c.number() {
                Some(n) => n,
                None => {
                    c.i = after;
                    0
                }
            };
            pre = Some((letter.to_owned(), n));
        } else {
            c.i = save;
        }
        // Post-release.
        let mut post = None;
        let save = c.i;
        if c.peek() == Some(b'-') && c.s.get(c.i + 1).is_some_and(u8::is_ascii_digit) {
            c.i += 1;
            post = c.number();
        } else {
            c.sep();
            if c.word(&["post", "rev", "r"]).is_some() {
                let after = c.i;
                c.sep();
                post = Some(match c.number() {
                    Some(n) => n,
                    None => {
                        c.i = after;
                        0
                    }
                });
            } else {
                c.i = save;
            }
        }
        // Development release.
        let mut dev = None;
        let save = c.i;
        c.sep();
        if c.word(&["dev"]).is_some() {
            let after = c.i;
            c.sep();
            dev = Some(match c.number() {
                Some(n) => n,
                None => {
                    c.i = after;
                    0
                }
            });
        } else {
            c.i = save;
        }
        // Local label.
        let mut local = None;
        if c.peek() == Some(b'+') {
            c.i += 1;
            let rest = std::str::from_utf8(&c.s[c.i..]).ok()?;
            let parts: Vec<&str> = rest.split(['-', '_', '.']).collect();
            if parts.iter().any(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_alphanumeric())) {
                return None;
            }
            local = Some(
                parts
                    .iter()
                    .map(|p| {
                        if p.bytes().all(|b| b.is_ascii_digit()) {
                            p.parse()
                                .map_or_else(|_| LocalPart::Text((*p).to_owned()), LocalPart::Num)
                        } else {
                            LocalPart::Text((*p).to_owned())
                        }
                    })
                    .collect(),
            );
            c.i = c.s.len();
        }
        if c.i != c.s.len() {
            return None;
        }
        Some(Self { epoch, release, pre, post, dev, local })
    }

    /// Whether this is a pre-release: a pre or dev segment.
    pub fn is_prerelease(&self) -> bool {
        self.dev.is_some() || self.pre.is_some()
    }

    fn key(&self) -> VersionKey {
        let mut release = self.release.clone();
        while release.len() > 1 && release.last() == Some(&0) {
            release.pop();
        }
        if release.len() == 1 && release[0] == 0 {
            // `packaging` strips every trailing zero, leaving an empty tuple.
            release.clear();
        }
        let pre = match (&self.pre, self.post, self.dev) {
            (None, None, Some(_)) => Bound::NegInf,
            (None, _, _) => Bound::PosInf,
            (Some((l, n)), _, _) => Bound::Val(l.clone(), *n),
        };
        let post = self.post.map_or(Bound::NegInf, |n| Bound::Val(String::new(), n));
        let dev = self.dev.map_or(Bound::PosInf, |n| Bound::Val(String::new(), n));
        let local = self.local.as_ref().map(|parts| {
            parts
                .iter()
                .map(|p| match p {
                    LocalPart::Num(n) => (true, *n, String::new()),
                    LocalPart::Text(t) => (false, 0, t.clone()),
                })
                .collect::<Vec<_>>()
        });
        VersionKey { epoch: self.epoch, release, pre, post, dev, local }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Bound {
    NegInf,
    Val(String, u64),
    PosInf,
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct VersionKey {
    epoch: u64,
    release: Vec<u64>,
    pre: Bound,
    post: Bound,
    dev: Bound,
    // `None` sorts first, as `NegativeInfinity`; numeric parts sort after
    // text parts, as `(i, "")` against `(NegativeInfinity, s)`.
    local: Option<Vec<(bool, u64, String)>>,
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key().cmp(&other.key())
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.epoch != 0 {
            write!(f, "{}!", self.epoch)?;
        }
        let release: Vec<String> = self.release.iter().map(u64::to_string).collect();
        f.write_str(&release.join("."))?;
        if let Some((l, n)) = &self.pre {
            write!(f, "{l}{n}")?;
        }
        if let Some(n) = self.post {
            write!(f, ".post{n}")?;
        }
        if let Some(n) = self.dev {
            write!(f, ".dev{n}")?;
        }
        if let Some(local) = &self.local {
            let parts: Vec<String> = local
                .iter()
                .map(|p| match p {
                    LocalPart::Num(n) => n.to_string(),
                    LocalPart::Text(t) => t.clone(),
                })
                .collect();
            write!(f, "+{}", parts.join("."))?;
        }
        Ok(())
    }
}

/// `packaging.utils.canonicalize_name`.
pub fn canonicalize_name(name: &str) -> String {
    let mut out = String::new();
    let mut in_sep = false;
    for ch in name.chars() {
        if matches!(ch, '-' | '_' | '.') {
            if !in_sep {
                out.push('-');
            }
            in_sep = true;
        } else {
            out.extend(ch.to_lowercase());
            in_sep = false;
        }
    }
    out
}

/// Python's `_canonical_prerelease_pin`: the `name==version` pin of an
/// unconditional exact pre-release requirement, or `None`.
pub fn canonical_prerelease_pin(raw: &Value) -> Option<String> {
    let text = raw.as_str()?.trim();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'-' | b'_' | b'.'))
    {
        i += 1;
    }
    let name = &text[..i];
    if name.is_empty()
        || !name.as_bytes()[0].is_ascii_alphanumeric()
        || !name.as_bytes()[name.len() - 1].is_ascii_alphanumeric()
    {
        return None;
    }
    let mut rest = text[i..].trim_start();
    if let Some(after) = rest.strip_prefix('[') {
        let end = after.find(']')?;
        rest = after[end + 1..].trim_start();
    }
    if rest.starts_with('@') {
        return None;
    }
    if rest.contains(';') {
        // A marker (or an unparseable one) is outside the contract.
        return None;
    }
    let mut specs = rest.trim();
    if let Some(inner) = specs.strip_prefix('(') {
        specs = inner.strip_suffix(')')?.trim();
    }
    if specs.is_empty() || specs.contains(',') {
        return None;
    }
    let (op, version) = ["===", "==", "!=", "<=", ">=", "~=", "<", ">"]
        .iter()
        .find_map(|op| specs.strip_prefix(op).map(|v| (*op, v.trim())))?;
    if op != "==" && op != "===" {
        return None;
    }
    let version = Version::parse(version)?;
    if !version.is_prerelease() {
        return None;
    }
    Some(format!("{}=={version}", canonicalize_name(name)))
}

fn prerelease_pin_requirements(requirements: Option<&Value>) -> Vec<String> {
    let Some(Value::Array(items)) = requirements else { return Vec::new() };
    let mut pins: Vec<String> = items.iter().filter_map(canonical_prerelease_pin).collect();
    pins.sort();
    pins.dedup();
    pins
}

/// Python truthiness of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `_latest_from_releases`.
pub fn latest_from_releases(
    releases: &Map<String, Value>,
    include_prereleases: bool,
) -> Option<String> {
    let mut best: Option<(Version, &String)> = None;
    for (key, files) in releases {
        if !truthy(files) {
            continue;
        }
        let Some(version) = Version::parse(key) else { continue };
        if !include_prereleases && version.is_prerelease() {
            continue;
        }
        if best.as_ref().is_none_or(|(b, _)| version > *b) {
            best = Some((version, key));
        }
    }
    best.map(|(_, key)| key.clone())
}

// ---------------------------------------------------------------------------
// Time helpers
// ---------------------------------------------------------------------------

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Python's `_coerce_checked_at`.
fn coerce_checked_at(value: Option<&Value>) -> Option<f64> {
    let Some(Value::Number(n)) = value else { return None };
    let f = n.as_f64()?;
    // Range of `datetime.fromtimestamp` (years 1 through 9999).
    (f.is_finite() && (-62_135_596_800.0..253_402_300_800.0).contains(&f)).then_some(f)
}

fn parse_iso(iso: &str) -> Option<chrono::DateTime<chrono::FixedOffset>> {
    use chrono::{DateTime, Local, NaiveDate, NaiveDateTime, TimeZone};
    if let Ok(dt) = DateTime::parse_from_rfc3339(iso) {
        return Some(dt);
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(&iso.replacen(' ', "T", 1)) {
        return Some(dt);
    }
    let naive = ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M"]
        .iter()
        .find_map(|f| NaiveDateTime::parse_from_str(iso, f).ok())
        .or_else(|| NaiveDate::parse_from_str(iso, "%Y-%m-%d").ok()?.and_hms_opt(0, 0, 0))?;
    Local.from_local_datetime(&naive).earliest().map(|dt| dt.fixed_offset())
}

fn elapsed_seconds(iso: &str) -> Option<i64> {
    let dt = parse_iso(iso)?;
    let delta = chrono::Utc::now().signed_duration_since(dt);
    Some(delta.num_seconds() - i64::from(delta.subsec_nanos() < 0))
}

/// Python's `sessions.format_relative_timestamp`.
pub fn format_relative_timestamp(iso: &str) -> String {
    let Some(seconds) = elapsed_seconds(iso) else { return String::new() };
    if seconds < 0 {
        return "just now".into();
    }
    if seconds < 60 {
        return format!("{seconds}s ago");
    }
    let minutes = seconds / 60;
    if minutes < 60 {
        return format!("{minutes}m ago");
    }
    let hours = minutes / 60;
    if hours < 24 {
        return format!("{hours}h ago");
    }
    let days = hours / 24;
    if days < 30 {
        return format!("{days}d ago");
    }
    if days < 365 {
        return format!("{}mo ago", days / 30);
    }
    format!("{}y ago", days / 365)
}

// ---------------------------------------------------------------------------
// Rich-style output
// ---------------------------------------------------------------------------

/// Wraps text as Rich's `console.print` does at `width` columns (words
/// broken at spaces, words longer than the line folded).
pub fn rich_wrap(text: &str, width: usize) -> String {
    let width = width.max(1);
    let mut out = Vec::new();
    for line in text.split('\n') {
        let mut current = String::new();
        let mut current_len = 0;
        let mut words: Vec<String> = Vec::new();
        let mut word = String::new();
        let mut in_space = false;
        for ch in line.chars() {
            if ch == ' ' {
                in_space = true;
                word.push(ch);
            } else {
                if in_space {
                    words.push(std::mem::take(&mut word));
                    in_space = false;
                }
                word.push(ch);
            }
        }
        if !word.is_empty() {
            words.push(word);
        }
        for w in words {
            let trimmed_len = w.trim_end_matches(' ').chars().count();
            if current_len + trimmed_len <= width {
                current.push_str(&w);
                current_len += w.chars().count();
                continue;
            }
            if !current.is_empty() {
                out.push(current.trim_end_matches(' ').to_owned());
            }
            let mut rest: Vec<char> = w.chars().collect();
            while rest.iter().rev().skip_while(|c| **c == ' ').count() > width {
                out.push(rest[..width].iter().collect());
                rest.drain(..width);
            }
            current_len = rest.len();
            current = rest.into_iter().collect();
        }
        out.push(current.trim_end_matches(' ').to_owned());
    }
    out.join("\n")
}

// ---------------------------------------------------------------------------
// The updater
// ---------------------------------------------------------------------------

/// Python's `InstallMethod` for this binary: always `"other"`.
pub const INSTALL_METHOD: &str = "other";

/// The update state and release source of one profile.
#[derive(Debug, Clone)]
pub struct Updater {
    /// The profile's `.state` directory (`latest_version.json`,
    /// `update_state.json`, `locks/update.lock`).
    pub state_dir: PathBuf,
    /// The OS cache directory, Python's `default_cache_dir()`.
    pub cache_dir: PathBuf,
    /// `config.toml` of the profile.
    pub config_file: PathBuf,
    /// The environment snapshot.
    pub env: Env,
    /// The PyPI JSON URL of `deepagents-code`.
    pub pypi_url: String,
    /// The installed version, Python's `__version__`.
    pub version: String,
    /// The console width for Rich-style wrapping.
    pub width: usize,
    /// The invoked program name, Python's `invoked_name()`.
    pub prog: String,
}

static THREAD_LOCK: AtomicBool = AtomicBool::new(false);

/// Holds the update lock while alive.
#[derive(Debug)]
pub struct UpdateLock {
    file: Option<File>,
    owns_thread_lock: bool,
}

impl Drop for UpdateLock {
    fn drop(&mut self) {
        if let Some(file) = self.file.take()
            && let Err(e) = file.unlock()
        {
            tracing::warn!("Failed to release the update lock: {e}");
        }
        if self.owns_thread_lock {
            THREAD_LOCK.store(false, AtomicOrdering::SeqCst);
        }
    }
}

/// Python's `default_cache_dir`.
pub fn default_cache_dir(env: &Env, state_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        if let Some(dir) = env.get("LOCALAPPDATA").filter(|v| !v.is_empty()) {
            return PathBuf::from(dir);
        }
    } else if !cfg!(target_os = "macos")
        && let Some(dir) = env.get("XDG_CACHE_HOME").filter(|v| !v.is_empty())
        && Path::new(dir).is_absolute()
    {
        return PathBuf::from(dir);
    }
    match env.home() {
        Some(home) if home.is_absolute() => {
            if cfg!(windows) {
                home.join("AppData").join("Local")
            } else if cfg!(target_os = "macos") {
                home.join("Library").join("Caches")
            } else {
                home.join(".cache")
            }
        }
        _ => state_dir.join("cache"),
    }
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

fn env_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" | "" => Some(false),
        _ => None,
    }
}

/// The parsed `config.toml`: `Ok(None)` when absent, `Err` when unreadable.
fn read_toml(path: &Path) -> Result<Option<toml_edit::DocumentMut>, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => text.parse::<toml_edit::DocumentMut>().map(Some).map_err(|e| e.to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

/// The `[update]` value of `key` and whether the `[update]` table is
/// unreadable (file unparsable or `update` not a table).
fn user_update_value(path: &Path, key: &str) -> (Option<toml_edit::Item>, bool) {
    match read_toml(path) {
        Err(_) => (None, true),
        Ok(None) => (None, false),
        Ok(Some(doc)) => match doc.get("update") {
            None => (None, false),
            Some(item) => match item.as_table_like() {
                Some(table) => (table.get(key).cloned(), false),
                None => (None, true),
            },
        },
    }
}

/// The outcome of a removal or install refusal, Python's
/// `ExtraInstallOutcome` / `ExtraRemovalOutcome`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
    /// Whether it succeeded.
    pub success: bool,
    /// Output or the refusal message.
    pub output: String,
}

impl Updater {
    /// The updater of a command context.
    pub fn from_context(ctx: &CommandContext<'_>) -> Self {
        let mut updater = Self::new(ctx.paths, ctx.env, ctx.width + 2);
        updater.prog = ctx.prog.to_owned();
        updater
    }

    /// The updater of a profile, with the real PyPI URL.
    pub fn new(paths: &Paths, env: &Env, width: usize) -> Self {
        let state_dir = paths.state_dir();
        Self {
            cache_dir: default_cache_dir(env, &state_dir),
            state_dir,
            config_file: paths.config_file(),
            env: env.clone(),
            pypi_url: PYPI_URL.into(),
            version: VERSION.into(),
            width,
            prog: "dcode".into(),
        }
    }

    /// `latest_version.json`, Python's `CACHE_FILE`.
    pub fn cache_file(&self) -> PathBuf {
        self.state_dir.join("latest_version.json")
    }

    /// `update_state.json`, Python's `UPDATE_STATE_FILE`.
    pub fn state_file(&self) -> PathBuf {
        self.state_dir.join("update_state.json")
    }

    /// The profile update lock, Python's `FALLBACK_UPDATE_LOCK_FILE`.
    pub fn lock_file(&self) -> PathBuf {
        self.state_dir.join("locks").join("update.lock")
    }

    /// Python's `UPDATE_LOG_DIR`.
    pub fn log_dir(&self) -> PathBuf {
        self.cache_dir.join("deepagents-code").join("update_logs")
    }

    fn user_agent(&self) -> String {
        format!("deepagents-code/{} update-check", self.version)
    }

    fn print(&self, io: &mut Io, text: &str) {
        let _ = writeln!(io.stdout, "{}", rich_wrap(text, self.width));
    }

    fn print_soft(io: &mut Io, text: &str) {
        let _ = writeln!(io.stdout, "{text}");
    }

    // --- settings --------------------------------------------------------

    /// Python's `is_update_check_enabled`: `DEEPAGENTS_CODE_NO_UPDATE_CHECK`
    /// (any non-blank value disables), then `[update].check`.
    pub fn is_update_check_enabled(&self) -> bool {
        if let Some(raw) = self.env.get(NO_UPDATE_CHECK_ENV)
            && !raw.trim().is_empty()
        {
            return false;
        }
        let (item, unreadable) = user_update_value(&self.config_file, "check");
        if unreadable {
            tracing::warn!("Could not read [update] config — using defaults");
            return true;
        }
        item.and_then(|i| i.as_bool()).unwrap_or(true)
    }

    fn auto_update_env(&self) -> Option<bool> {
        let raw = self.env.get(AUTO_UPDATE_ENV)?;
        if raw.trim().is_empty() {
            return Some(false);
        }
        let parsed = env_bool(raw);
        if parsed.is_none() {
            tracing::warn!("Ignoring {AUTO_UPDATE_ENV}={} (expected bool)", py_repr(raw));
        }
        parsed
    }

    /// Python's `is_auto_update_enabled` (default on).
    pub fn is_auto_update_enabled(&self) -> bool {
        if let Some(value) = self.auto_update_env() {
            return value;
        }
        let (item, unreadable) = user_update_value(&self.config_file, "auto_update");
        if unreadable {
            tracing::warn!(
                "Could not read [update] config; disabling auto-update until it is readable"
            );
            return false;
        }
        item.and_then(|i| i.as_bool()).unwrap_or(true)
    }

    /// Python's `is_auto_update_explicitly_set`.
    pub fn is_auto_update_explicitly_set(&self) -> bool {
        if self.auto_update_env().is_some() {
            return true;
        }
        matches!(user_update_value(&self.config_file, "auto_update"), (Some(i), false) if i.as_bool().is_some())
    }

    /// Python's `set_auto_update`: writes `[update].auto_update`.
    ///
    /// # Errors
    ///
    /// When `config.toml` cannot be read, parsed or written.
    pub fn set_auto_update(&self, enabled: bool) -> Result<(), String> {
        let path = &self.config_file;
        let mut doc = read_toml(path)
            .map_err(|e| format!("could not update {}: {e}", path.display()))?
            .unwrap_or_default();
        if doc.get("update").and_then(toml_edit::Item::as_table_like).is_none() {
            doc.insert("update", toml_edit::Item::Table(toml_edit::Table::new()));
        }
        let table = doc["update"]
            .as_table_like_mut()
            .ok_or_else(|| format!("could not update {}", path.display()))?;
        if table.get("auto_update").and_then(toml_edit::Item::as_bool) == Some(enabled) {
            return Ok(());
        }
        table.insert("auto_update", toml_edit::value(enabled));
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let tmp = path.with_extension("toml.tmp");
        std::fs::write(&tmp, doc.to_string()).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())
    }

    // --- update state ------------------------------------------------------

    fn read_state(&self) -> Map<String, Value> {
        match read_json(&self.state_file()) {
            Some(Value::Object(map)) => map,
            _ => Map::new(),
        }
    }

    fn write_state(&self, patch: Map<String, Value>, remove: &[&str]) -> bool {
        let mut data = self.read_state();
        for key in remove {
            data.shift_remove(*key);
        }
        data.extend(patch);
        let path = self.state_file();
        let result = path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&path, crate::output::py_dumps(&Value::Object(data))));
        if let Err(e) = result {
            tracing::warn!("Failed to write update state to {}: {e}", path.display());
            return false;
        }
        true
    }

    /// Python's `should_notify_update`.
    pub fn should_notify_update(&self, latest: &str) -> bool {
        let data = self.read_state();
        let notified_at = data.get("notified_at").and_then(Value::as_f64);
        let notified_version = data.get("notified_version").and_then(Value::as_str);
        !(notified_at.is_some_and(|at| now() - at < CACHE_TTL) && notified_version == Some(latest))
    }

    /// Python's `mark_update_notified`.
    pub fn mark_update_notified(&self, latest: &str) {
        let mut patch = Map::new();
        patch.insert("notified_at".into(), json!(now()));
        patch.insert("notified_version".into(), json!(latest));
        self.write_state(patch, &[]);
    }

    /// Python's `clear_update_notified`: the update modal re-opens next
    /// launch.
    pub fn clear_update_notified(&self) {
        self.write_state(Map::new(), &["notified_at", "notified_version"]);
    }

    /// The facts of Python's `_check_for_updates_impl` (`None` when PyPI
    /// is unreachable or checks are off).
    pub async fn in_session_check(&self, periodic: bool) -> Option<crate::tui::app::UpdateCheck> {
        if !self.is_update_check_enabled() {
            return None;
        }
        let (available, latest) = self.is_update_available(periodic, None).await;
        let latest = latest?;
        let available = available && !self.is_installed_version_at_least(&latest);
        let auto_update = self.is_auto_update_enabled();
        let should_notify = available && self.should_notify_update(&latest);
        let needs_prereleases =
            should_notify && !auto_update && self.release_requires_prereleases(&latest).await;
        let upgrade_cmd = if needs_prereleases {
            self.upgrade_command(Some(true), Some(&latest))
        } else {
            self.upgrade_command(None, None)
        };
        let release_age = self.format_release_age_parenthetical(&latest);
        let installed_age = self.format_installed_age_suffix(&self.version);
        Some(crate::tui::app::UpdateCheck {
            summary: crate::tui::app::format_update_summary(
                &latest,
                &self.version,
                &release_age,
                &installed_age,
            ),
            installed: self.version.clone(),
            installed_days_old: if available { self.installed_days_old() } else { None },
            latest,
            available,
            auto_update,
            should_notify,
            release_age,
            installed_age,
            upgrade_cmd,
        })
    }

    /// Python's `should_defer_startup_auto_update_for_resume`.
    pub fn should_defer_startup_auto_update_for_resume(&self) -> bool {
        let data = self.read_state();
        let t = now();
        match coerce_checked_at(data.get(RESUME_DEFERRED_AT_KEY)) {
            Some(at) if at <= t => t - at < RESUME_AUTO_UPDATE_GRACE_PERIOD,
            _ => {
                let mut patch = Map::new();
                patch.insert(RESUME_DEFERRED_AT_KEY.into(), json!(t));
                self.write_state(patch, &[])
            }
        }
    }

    /// Python's `clear_resume_auto_update_deferral`.
    pub fn clear_resume_auto_update_deferral(&self) {
        if self.read_state().contains_key(RESUME_DEFERRED_AT_KEY) {
            self.write_state(Map::new(), &[RESUME_DEFERRED_AT_KEY]);
        }
    }

    fn should_skip_after_failure(&self, version: &str) -> bool {
        let data = self.read_state();
        data.get(FAILED_VERSION_KEY).and_then(Value::as_str) == Some(version)
            && data.get(DEFERRED_KEY) != Some(&Value::Bool(true))
            && data
                .get(FAILED_AT_KEY)
                .and_then(|v| if v.is_boolean() { None } else { v.as_f64() })
                .is_some_and(|at| now() - at < STARTUP_AUTO_UPDATE_FAILURE_COOLDOWN)
    }

    fn mark_startup_failed(&self, version: &str) -> bool {
        let mut patch = Map::new();
        patch.insert(FAILED_VERSION_KEY.into(), json!(version));
        patch.insert(FAILED_AT_KEY.into(), json!(now()));
        patch.insert(DEFERRED_KEY.into(), json!(false));
        self.write_state(patch, &[])
    }

    fn should_announce_auto_update_default(&self) -> bool {
        !self.is_auto_update_explicitly_set()
            && !self.read_state().get("auto_update_default_acknowledged").is_some_and(truthy)
    }

    fn mark_auto_update_default_acknowledged(&self) -> bool {
        let mut patch = Map::new();
        patch.insert("auto_update_default_acknowledged".into(), json!(true));
        self.write_state(patch, &[])
    }

    // --- version cache -------------------------------------------------------

    fn read_cache(&self) -> Option<Map<String, Value>> {
        match read_json(&self.cache_file())? {
            Value::Object(map) => Some(map),
            _ => None,
        }
    }

    fn write_cache(&self, data: &Map<String, Value>) -> std::io::Result<()> {
        let path = self.cache_file();
        let dir = path.parent().unwrap_or(Path::new("."));
        std::fs::create_dir_all(dir)?;
        let tmp = dir.join(format!(".latest_version-{}.tmp", uuid::Uuid::now_v7().simple()));
        let result = std::fs::write(&tmp, crate::output::py_dumps(&Value::Object(data.clone())))
            .and_then(|()| std::fs::rename(&tmp, &path));
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    /// Python's `get_cached_update_available`: never contacts PyPI.
    pub fn get_cached_update_available(&self) -> (bool, Option<String>) {
        let Some(installed) = Version::parse(&self.version) else {
            tracing::warn!(
                "Installed version {} is not PEP 440 compliant; cache-only update checks \
                 disabled for this install",
                py_repr(&self.version)
            );
            return (false, None);
        };
        let key = if installed.is_prerelease() { "version_prerelease" } else { "version" };
        let Some(data) = self.read_cache() else { return (false, None) };
        let Some(checked_at) = coerce_checked_at(data.get("checked_at")) else {
            return (false, None);
        };
        if now() - checked_at >= CACHE_TTL {
            return (false, None);
        }
        let Some(value) = data.get(key).and_then(Value::as_str) else { return (false, None) };
        match Version::parse(value) {
            Some(latest) => (latest > installed, Some(value.to_owned())),
            None => (false, None),
        }
    }

    async fn fetch_json(&self, url: &str, bypass_cache: bool) -> Result<Value, String> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(3))
            .build()
            .map_err(|e| e.to_string())?;
        let mut target = url::Url::parse(url).map_err(|e| e.to_string())?;
        if bypass_cache {
            target.query_pairs_mut().append_pair("_", &uuid::Uuid::now_v7().simple().to_string());
        }
        let mut request = client.get(target).header("User-Agent", self.user_agent());
        if bypass_cache {
            request = request.header("Cache-Control", "no-cache").header("Pragma", "no-cache");
        }
        let response = request.send().await.map_err(|e| e.to_string())?;
        let response = response.error_for_status().map_err(|e| e.to_string())?;
        let text = response.text().await.map_err(|e| e.to_string())?;
        serde_json::from_str(&text).map_err(|e| e.to_string())
    }

    /// Python's `get_latest_version`: the latest release (pre-releases
    /// included on request), from a fresh cache or PyPI; `None` on failure.
    pub async fn get_latest_version(
        &self,
        bypass_cache: bool,
        include_prereleases: bool,
    ) -> Option<String> {
        let key = if include_prereleases { "version_prerelease" } else { "version" };
        let mut cached_version = None;
        if !bypass_cache && let Some(data) = self.read_cache() {
            let checked_at = match data.get("checked_at") {
                None => Some(0.0),
                Some(v) if v.is_boolean() => Some(if v == &Value::Bool(true) { 1.0 } else { 0.0 }),
                Some(v) => v.as_f64(),
            };
            if let Some(checked_at) = checked_at {
                let fresh = now() - checked_at < CACHE_TTL;
                if fresh && let Some(value) = data.get(key) {
                    cached_version = value.as_str().map(str::to_owned);
                    let has_installed_time = data
                        .get("release_times")
                        .and_then(Value::as_object)
                        .is_some_and(|t| t.contains_key(&self.version));
                    if has_installed_time {
                        return cached_version;
                    }
                }
            }
        }
        let payload = match self.fetch_json(&self.pypi_url, bypass_cache).await {
            Ok(p) => p,
            Err(e) => {
                tracing::debug!("Failed to fetch latest version from PyPI: {e}");
                return cached_version;
            }
        };
        let Some(info) = payload.get("info").and_then(Value::as_object) else {
            tracing::debug!("PyPI response missing object 'info' key");
            return cached_version;
        };
        let Some(stable) = info.get("version").and_then(Value::as_str).map(str::to_owned) else {
            tracing::debug!("PyPI response missing string 'info.version' key");
            return cached_version;
        };
        let empty = Map::new();
        let releases = payload.get("releases").and_then(Value::as_object).unwrap_or(&empty);
        let prerelease = latest_from_releases(releases, true);
        let stable_pins = prerelease_pin_requirements(info.get("requires_dist"));

        let mut release_times = Map::new();
        for ver in [Some(stable.as_str()), prerelease.as_deref(), Some(self.version.as_str())]
            .into_iter()
            .flatten()
        {
            if ver.is_empty() {
                continue;
            }
            if let Some(Value::Array(files)) = releases.get(ver)
                && let Some(ts) = files
                    .first()
                    .and_then(|f| f.get("upload_time_iso_8601"))
                    .and_then(Value::as_str)
            {
                release_times.insert(ver.to_owned(), json!(ts));
            }
        }
        let mut pins = self
            .read_cache()
            .and_then(|d| d.get(RELEASE_PRERELEASE_PINS_KEY).and_then(Value::as_object).cloned())
            .unwrap_or_default();
        pins.insert(stable.clone(), json!(stable_pins));
        let mut data = Map::new();
        data.insert("version".into(), json!(stable));
        data.insert("version_prerelease".into(), json!(prerelease));
        data.insert("release_times".into(), Value::Object(release_times));
        data.insert(RELEASE_PRERELEASE_PINS_KEY.into(), Value::Object(pins));
        data.insert("checked_at".into(), json!(now()));
        if let Err(e) = self.write_cache(&data) {
            tracing::debug!("Failed to write update-check cache: {e}");
        }
        if include_prereleases { prerelease } else { Some(stable) }
    }

    /// Python's `is_update_available`: `(available, latest)`, `latest` being
    /// `None` when PyPI could not be read.
    pub async fn is_update_available(
        &self,
        bypass_cache: bool,
        include_prereleases: Option<bool>,
    ) -> (bool, Option<String>) {
        let Some(installed) = Version::parse(&self.version) else {
            tracing::warn!(
                "Installed version {} is not PEP 440 compliant; update checks disabled for this \
                 install",
                py_repr(&self.version)
            );
            return (false, None);
        };
        let include = include_prereleases.unwrap_or_else(|| installed.is_prerelease());
        let Some(latest) = self.get_latest_version(bypass_cache, include).await else {
            return (false, None);
        };
        match Version::parse(&latest) {
            Some(v) => (v > installed, Some(latest)),
            None => (false, None),
        }
    }

    /// Python's `is_installed_version_at_least`.
    pub fn is_installed_version_at_least(&self, version: &str) -> bool {
        match (Version::parse(&self.version), Version::parse(version)) {
            (Some(a), Some(b)) => a >= b,
            _ => false,
        }
    }

    /// Python's `release_prerelease_pins`.
    pub async fn release_prerelease_pins(&self, version: &str) -> Vec<String> {
        if version.is_empty() {
            return Vec::new();
        }
        if let Some(cached) = self
            .read_cache()
            .and_then(|d| d.get(RELEASE_PRERELEASE_PINS_KEY)?.get(version)?.as_array().cloned())
        {
            let mut pins: Vec<String> =
                cached.iter().filter_map(canonical_prerelease_pin).collect();
            pins.sort();
            pins.dedup();
            if pins.len() == cached.len() {
                return pins;
            }
        }
        let base = self.pypi_url.strip_suffix("/json").unwrap_or(&self.pypi_url);
        let url = format!("{base}/{version}/json");
        let pins = match self.fetch_json(&url, false).await {
            Ok(payload) => prerelease_pin_requirements(
                payload.get("info").and_then(|i| i.get("requires_dist")),
            ),
            Err(e) => {
                tracing::warn!(
                    "Failed to fetch dependency metadata for v{version} from PyPI; assuming no \
                     pre-release admission: {e}"
                );
                return Vec::new();
            }
        };
        let mut data = self.read_cache().unwrap_or_default();
        let mut values = data
            .get(RELEASE_PRERELEASE_PINS_KEY)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        values.insert(version.to_owned(), json!(pins));
        data.insert(RELEASE_PRERELEASE_PINS_KEY.into(), Value::Object(values));
        if !data.contains_key("checked_at") {
            data.insert("checked_at".into(), json!(now()));
        }
        if let Err(e) = self.write_cache(&data) {
            tracing::debug!("Failed to write release pre-release pins cache: {e}");
        }
        pins
    }

    /// Python's `release_requires_prereleases`.
    pub async fn release_requires_prereleases(&self, version: &str) -> bool {
        !self.release_prerelease_pins(version).await.is_empty()
    }

    fn release_time(&self, version: &str) -> Option<String> {
        self.read_cache()?.get("release_times")?.get(version)?.as_str().map(str::to_owned)
    }

    fn release_age(&self, version: &str) -> String {
        let age =
            self.release_time(version).map(|t| format_relative_timestamp(&t)).unwrap_or_default();
        if age.is_empty() { String::new() } else { format!("released {age}") }
    }

    /// Python's `format_age_suffix`: `", released Nd ago"` or `""`.
    pub fn format_age_suffix(&self, version: &str) -> String {
        let age = self.release_age(version);
        if age.is_empty() { age } else { format!(", {age}") }
    }

    /// Python's `format_release_age_parenthetical`: `" (released Nd ago)"`.
    pub fn format_release_age_parenthetical(&self, version: &str) -> String {
        let age = self.release_age(version);
        if age.is_empty() { age } else { format!(" ({age})") }
    }

    /// Python's `installed_days_old`: whole days since the installed
    /// release (cache only), `None` when its time is unknown.
    pub fn installed_days_old(&self) -> Option<i64> {
        let seconds = self.release_time(&self.version).and_then(|t| elapsed_seconds(&t))?;
        Some(seconds.div_euclid(86_400).max(0))
    }

    /// Python's `is_installation_stale`: a cached update is available and
    /// the installed release is at least [`INSTALLED_STALE_NOTICE_DAYS`]
    /// old (never with update checks off).
    pub fn is_installation_stale(&self) -> bool {
        if !self.is_update_check_enabled() {
            return false;
        }
        let (available, _) = self.get_cached_update_available();
        available && self.installed_days_old().is_some_and(|d| d >= INSTALLED_STALE_NOTICE_DAYS)
    }

    /// Python's `format_installed_age_suffix`: `" (N days old)"` from a week.
    pub fn format_installed_age_suffix(&self, version: &str) -> String {
        let Some(seconds) = self.release_time(version).and_then(|t| elapsed_seconds(&t)) else {
            return String::new();
        };
        let days = seconds.div_euclid(86_400).max(0);
        if days < INSTALLED_AGE_NOTICE_DAYS {
            return String::new();
        }
        format!(" ({days} {} old)", if days == 1 { "day" } else { "days" })
    }

    /// Python's `upgrade_command` for the `"other"` install method.
    pub fn upgrade_command(
        &self,
        include_prereleases: Option<bool>,
        version: Option<&str>,
    ) -> String {
        let include = include_prereleases
            .unwrap_or_else(|| Version::parse(&self.version).is_some_and(|v| v.is_prerelease()));
        if let Some(version) = version {
            let requirement = match Version::parse(version) {
                Some(v) => shell_quote(&format!("deepagents-code=={v}")),
                None => "deepagents-code".into(),
            };
            let mut cmd = format!("uv tool install -U {requirement}");
            if include {
                cmd.push_str(" --prerelease allow");
            }
            return cmd;
        }
        if include {
            return UV_PRERELEASE_UPGRADE_COMMAND.into();
        }
        FALLBACK_UPGRADE_COMMAND.into()
    }

    // --- logs and lock -------------------------------------------------------

    fn cleanup_update_logs(&self) {
        let Ok(entries) = std::fs::read_dir(self.log_dir()) else { return };
        let mut logs: Vec<(PathBuf, SystemTime)> = entries
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "log"))
            .filter_map(|e| {
                let meta = e.metadata().ok()?;
                meta.is_file().then(|| (e.path(), meta.modified().unwrap_or(UNIX_EPOCH)))
            })
            .collect();
        logs.sort_by_key(|entry| std::cmp::Reverse(entry.1));
        let cutoff = SystemTime::now()
            .checked_sub(Duration::from_secs(UPDATE_LOG_RETENTION_DAYS * 86_400))
            .unwrap_or(UNIX_EPOCH);
        for (idx, (path, mtime)) in logs.iter().enumerate() {
            if idx >= UPDATE_LOG_MAX_FILES || *mtime < cutoff {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    /// Python's `create_update_log_path`.
    pub fn create_update_log_path(&self) -> PathBuf {
        self.cleanup_update_logs();
        let stamp = chrono::Utc::now().format("%Y%m%d-%H%M%S");
        self.log_dir().join(format!("{stamp}-update.log"))
    }

    /// Python's `create_update_log_file`.
    pub fn create_update_log_file(&self) -> Option<PathBuf> {
        let path = self.create_update_log_path();
        let created = path.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| {
            std::fs::OpenOptions::new().create(true).append(true).open(&path).map(drop)
        });
        match created {
            Ok(()) => Some(path),
            Err(e) => {
                tracing::warn!(
                    "Could not create update log at {}; not advertising it: {e}",
                    path.display()
                );
                None
            }
        }
    }

    /// Python's `update_install_lock`: `None` when another holder has it;
    /// fails open when the lock file is unusable.
    pub fn try_update_lock(&self) -> Option<UpdateLock> {
        if THREAD_LOCK.swap(true, AtomicOrdering::SeqCst) {
            tracing::info!("Skipping update install; one is already running in this process");
            return None;
        }
        let path = self.lock_file();
        let opened = path.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| {
            std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&path)
        });
        let file = match opened {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!(
                    "Proceeding without the update lock; could not create {}: {e}",
                    path.display()
                );
                return Some(UpdateLock { file: None, owns_thread_lock: true });
            }
        };
        match file.try_lock() {
            Ok(()) => Some(UpdateLock { file: Some(file), owns_thread_lock: true }),
            Err(std::fs::TryLockError::WouldBlock) => {
                THREAD_LOCK.store(false, AtomicOrdering::SeqCst);
                tracing::info!(
                    "Skipping update install; {} is held by another dcode process",
                    path.display()
                );
                None
            }
            Err(std::fs::TryLockError::Error(e)) => {
                tracing::warn!(
                    "Proceeding without the update lock; could not acquire {}: {e}",
                    path.display()
                );
                Some(UpdateLock { file: None, owns_thread_lock: true })
            }
        }
    }
}

/// Python's `_shell_quote`.
pub fn shell_quote(arg: &str) -> String {
    if cfg!(windows) {
        return format!("\"{arg}\"");
    }
    shlex_quote(arg)
}

/// Python's `shlex.quote`.
pub fn shlex_quote(arg: &str) -> String {
    if arg.is_empty() {
        return "''".into();
    }
    if arg.chars().all(|c| c.is_ascii_alphanumeric() || "@%+=:,./-_".contains(c)) {
        return arg.into();
    }
    format!("'{}'", arg.replace('\'', "'\"'\"'"))
}

/// Python's `format_log_follow_command`.
pub fn format_log_follow_command(path: &Path) -> String {
    let text = path.display().to_string();
    if cfg!(windows) {
        return format!("Get-Content -Wait -LiteralPath '{}'", text.replace('\'', "''"));
    }
    format!("tail -f {}", shlex_quote(&text))
}

/// Python's `is_valid_extra_name` / `is_valid_package_name`.
pub fn is_valid_extra_name(name: &str) -> bool {
    let b = name.as_bytes();
    !b.is_empty()
        && b[0].is_ascii_alphanumeric()
        && b[b.len() - 1].is_ascii_alphanumeric()
        && b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
}

/// Python's `install_extras_command` for the extras the Python distribution
/// metadata would list: none, since this binary has none.
pub fn install_extra_command(extra: &str) -> String {
    format!(
        "curl -LsSf https://langch.in/dcode | DEEPAGENTS_CODE_EXTRAS={} bash",
        shlex_quote(extra)
    )
}

fn first_chars(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

fn last_chars(text: &str, n: usize) -> String {
    let count = text.chars().count();
    text.chars().skip(count.saturating_sub(n)).collect()
}

/// Python's `perform_upgrade` for this install method.
pub fn perform_upgrade() -> (bool, String) {
    (false, UNSUPPORTED_UPGRADE.into())
}

/// Python's `perform_install_extra` for this install method.
pub fn perform_install_extra(extra: &str) -> Outcome {
    if !is_valid_extra_name(extra) {
        return Outcome {
            success: false,
            output: format!(
                "Invalid extra name {}: must match ^[A-Za-z0-9](?:[-_.A-Za-z0-9]*[A-Za-z0-9])?$",
                py_repr(extra)
            ),
        };
    }
    Outcome {
        success: false,
        output: format!(
            "Unsupported install method detected — cannot add extras without knowing which \
             environment provides `dcode`. Reinstall with `{}` to switch to a uv-managed tool \
             install with extras.",
            install_extra_command(extra)
        ),
    }
}

/// Python's `perform_install_package` for this install method.
pub fn perform_install_package() -> Outcome {
    Outcome {
        success: false,
        output: "Unsupported install method detected — cannot add packages without knowing which \
                 environment provides `dcode`. Reinstall dcode as a uv-managed tool (see the \
                 installation docs) to enable adding packages."
            .into(),
    }
}

/// Python's `uninstall_extra_method_error` for this install method.
pub const UNINSTALL_METHOD_ERROR: &str = "Unsupported install method detected — cannot remove \
     extras without knowing which environment provides `dcode`.";

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

fn read_reply(stdin: &Stdin, io: &mut Io, prompt: &str) -> Option<String> {
    let _ = write!(io.stdout, "{prompt}");
    let _ = io.stdout.flush();
    if !matches!(stdin, Stdin::Terminal) {
        return None;
    }
    let mut line = String::new();
    match std::io::stdin().lock().read_line(&mut line) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(line),
    }
}

/// `dcode update`, `install` and `uninstall`; the exit code.
pub async fn run_update_command(ctx: &CommandContext<'_>, io: &mut Io) -> i32 {
    let updater = Updater::from_context(ctx);
    match ctx.command {
        "install" => {
            let Some(name) = ctx.ns.text("install_target").filter(|n| !n.is_empty()) else {
                let _ = io.stdout.write_all(
                    crate::help::screen("install", ctx.paths, ctx.prog, ctx.width).as_bytes(),
                );
                return 2;
            };
            let package = ctx.ns.flag("install_package") || ctx.ns.flag("package");
            let yes = ctx.ns.flag("install_yes") || ctx.ns.flag("yes");
            run_install_request(&updater, ctx.stdin, io, name, package, yes)
        }
        "uninstall" => {
            let Some(name) = ctx.ns.text("uninstall_target").filter(|n| !n.is_empty()) else {
                let _ = io.stdout.write_all(
                    crate::help::screen("uninstall", ctx.paths, ctx.prog, ctx.width).as_bytes(),
                );
                return 2;
            };
            run_uninstall_request(&updater, io, name)
        }
        _ => run_update(&updater, io, ctx.ns.flag("prerelease")).await,
    }
}

/// The update flags of the main parser, in Python's order: the
/// `--prerelease` check, `--update`, `--uninstall`, the `--package` check,
/// `--install` and `--auto-update`. `Some(exit code)` when one of them ran
/// (Python exits there), `None` to continue the launch.
///
/// Call it from the launch path where Python checks them: after the
/// `--quiet`/`--no-stream` checks and before `--default-model`.
pub async fn run_update_flags(ctx: &CommandContext<'_>, io: &mut Io) -> Option<i32> {
    let ns = ctx.ns;
    let update_command = ctx.command == "update";
    if ns.flag("prerelease") && !(ns.flag("update") || update_command) {
        let _ =
            writeln!(io.stderr, "Error: --prerelease requires --update or the update subcommand");
        return Some(2);
    }
    let updater = Updater::from_context(ctx);
    if ns.flag("update") || update_command {
        return Some(run_update(&updater, io, ns.flag("prerelease")).await);
    }
    if let Some(name) = ns.text("uninstall") {
        return Some(run_uninstall_request(&updater, io, name));
    }
    let install = ns.text("install").filter(|n| !n.is_empty());
    if ns.flag("package") && install.is_none() {
        updater.print(
            io,
            "Error: --package requires `dcode install <package> --package` (or the `--install \
             <package>` alias).",
        );
        return Some(2);
    }
    if let Some(name) = install {
        return Some(run_install_request(
            &updater,
            ctx.stdin,
            io,
            name,
            ns.flag("package"),
            ns.flag("yes"),
        ));
    }
    if ns.flag("auto_update") {
        return Some(run_auto_update_toggle(&updater, ctx.paths, io));
    }
    None
}

/// `dcode --auto-update`: toggles `[update].auto_update`.
pub fn run_auto_update_toggle(updater: &Updater, paths: &Paths, io: &mut Io) -> i32 {
    let new_state = !updater.is_auto_update_enabled();
    if let Err(e) = updater.set_auto_update(new_state) {
        tracing::warn!("--auto-update failed: filesystem error: {e}");
        updater.print(
            io,
            &format!(
                "Error: Failed to toggle auto-updates. Check permissions for {}",
                paths.display(&paths.root)
            ),
        );
        return 1;
    }
    let effective = updater.is_auto_update_enabled();
    if effective == new_state {
        let label = if new_state { "enabled" } else { "disabled" };
        updater.print(io, &format!("Auto-updates {label}."));
    } else {
        let blame = if updater.env.get(AUTO_UPDATE_ENV).is_some() {
            AUTO_UPDATE_ENV
        } else {
            "a higher-precedence config source"
        };
        let label = if effective { "enabled" } else { "disabled" };
        updater.print(
            io,
            &format!("Preference saved, but auto-updates remain {label} due to {blame}."),
        );
    }
    0
}

/// `dcode update` / `dcode --update`; the exit code.
pub async fn run_update(updater: &Updater, io: &mut Io, prerelease: bool) -> i32 {
    let version = updater.version.clone();
    let include = prerelease.then_some(true);
    if prerelease {
        updater.print(io, &format!("Error: {PRERELEASE_UNSUPPORTED_MESSAGE}"));
        return 1;
    }
    let (mut available, mut latest) =
        if include.is_none() { updater.get_cached_update_available() } else { (false, None) };
    if !available {
        updater.print(io, "Checking for updates...");
        (available, latest) = updater.is_update_available(true, include).await;
    }
    let Some(latest) = latest else {
        updater.print(
            io,
            "Warning: Could not determine the latest version. Check your network and try again.",
        );
        return 1;
    };
    if !available {
        let age = updater.format_age_suffix(&version);
        updater.print(io, &format!("Already on the latest version (v{version}{age})."));
        return 0;
    }
    if updater.release_requires_prereleases(&latest).await {
        // Python's `prerelease_upgrade_supported` refuses every non-uv install.
        updater.print(io, &format!("Error: {PRERELEASE_UNSUPPORTED_MESSAGE}"));
        return 1;
    }
    let (success, output) = {
        let Some(_lock) = updater.try_update_lock() else {
            updater.print(
                io,
                "Another dcode session is currently updating. Try again after it finishes.",
            );
            return 1;
        };
        let release_age = updater.format_release_age_parenthetical(&latest);
        let installed_age = updater.format_installed_age_suffix(&version);
        updater.print(
            io,
            &format!(
                "Update available: v{latest}{release_age}. Currently installed: \
                 {version}{installed_age}. Upgrading..."
            ),
        );
        if updater.env.get(DEBUG_UPDATE_ENV).is_some_and(|v| !v.is_empty()) {
            updater.print(io, "Skipped update install (debug mode).");
            return 0;
        }
        let log_path = updater.create_update_log_file();
        if let Some(path) = &log_path {
            updater.print(io, &format!("Update log: {}", format_log_follow_command(path)));
        }
        perform_upgrade()
    };
    if success {
        updater.print(io, &format!("Updated to v{latest}."));
        return 0;
    }
    let cmd = updater.upgrade_command(None, None);
    let detail =
        if output.is_empty() { String::new() } else { format!(": {}", first_chars(&output, 200)) };
    updater.print(io, &format!("Auto-update failed{detail}\nRun manually: {cmd}"));
    1
}

/// `dcode install NAME` / `dcode --install NAME`; the exit code.
pub fn run_install_request(
    updater: &Updater,
    stdin: &Stdin,
    io: &mut Io,
    name: &str,
    package: bool,
    yes: bool,
) -> i32 {
    if package {
        return run_install_package(updater, stdin, io, name, yes);
    }
    let extra = name;
    if !is_valid_extra_name(extra) {
        updater.print(
            io,
            &format!(
                "Error: Invalid extra name '{extra}'. Extra names must be alphanumeric with `-`, \
                 `_`, or `.` (PEP 508)."
            ),
        );
        return 2;
    }
    if BUILT_IN_EXTRAS.contains(&extra) {
        updater.print(io, &format!("Extra '{extra}' is already included in this build of dcode."));
        return 0;
    }
    let mut manual_cmd = install_extra_command(extra);
    if !known_extras().contains(&extra) {
        updater.print(
            io,
            &format!(
                "Warning: '{extra}' is not a known extra.\nKnown extras: {}",
                known_extras().join(", ")
            ),
        );
        if !yes {
            if !matches!(stdin, Stdin::Terminal) {
                updater.print(
                    io,
                    "Error: Refusing unknown extra in non-interactive mode. Pass --yes to override.",
                );
                return 2;
            }
            let Some(reply) = read_reply(stdin, io, "Continue anyway? [y/N] ") else {
                // Python's `input()` raises `EOFError`, caught as a failure.
                updater.print(io, "Error: EOFError: EOF when reading a line");
                updater.print(io, &format!("Run manually: {manual_cmd}"));
                return 1;
            };
            if !matches!(reply.trim().to_lowercase().as_str(), "y" | "yes") {
                updater.print(io, "Aborted.");
                return 1;
            }
        }
    }
    updater.print(io, &format!("Installing extra '{extra}'..."));
    let log_path = updater.create_update_log_path();
    updater.print(io, &format!("Install log: {}", format_log_follow_command(&log_path)));
    let outcome = perform_install_extra(extra);
    if outcome.success {
        updater.print(io, &format!("Installed extra '{extra}'."));
        return 0;
    }
    let detail = if outcome.output.is_empty() {
        String::new()
    } else {
        format!(": {}", last_chars(&outcome.output, 200))
    };
    manual_cmd = install_extra_command(extra);
    updater.print(
        io,
        &format!("Install failed{detail}\nLog: {}\nRun manually: {manual_cmd}", log_path.display()),
    );
    1
}

fn run_install_package(
    updater: &Updater,
    stdin: &Stdin,
    io: &mut Io,
    package: &str,
    yes: bool,
) -> i32 {
    if !is_valid_extra_name(package) {
        updater.print(
            io,
            &format!(
                "Error: Invalid package name '{package}'. Package names must be alphanumeric with \
                 `-`, `_`, or `.` (PEP 508)."
            ),
        );
        return 2;
    }
    updater.print(
        io,
        &format!(
            "This will install the package '{package}' into the dcode environment (this runs \
             third-party code)."
        ),
    );
    if !yes {
        if !matches!(stdin, Stdin::Terminal) {
            updater.print(
                io,
                "Error: Refusing package install in non-interactive mode. Pass --yes to proceed.",
            );
            return 2;
        }
        let Some(reply) = read_reply(stdin, io, &format!("Install package '{package}'? [y/N] "))
        else {
            updater.print(io, "\nAborted.");
            return 130;
        };
        if !matches!(reply.trim().to_lowercase().as_str(), "y" | "yes") {
            updater.print(io, "Aborted.");
            return 1;
        }
    }
    updater.print(io, &format!("Installing package '{package}'..."));
    let log_path = updater.create_update_log_path();
    updater.print(io, &format!("Install log: {}", format_log_follow_command(&log_path)));
    let outcome = perform_install_package();
    let detail = format!(": {}", last_chars(&outcome.output, 200));
    updater.print(io, &format!("Install failed{detail}\nLog: {}", log_path.display()));
    1
}

/// `dcode uninstall NAME` / `dcode --uninstall NAME`; the exit code.
pub fn run_uninstall_request(updater: &Updater, io: &mut Io, name: &str) -> i32 {
    if !is_valid_extra_name(name) {
        updater.print(io, &format!("Error: Invalid extra name '{name}'."));
        return 2;
    }
    updater.print(io, &format!("Error: {UNINSTALL_METHOD_ERROR}"));
    1
}

// ---------------------------------------------------------------------------
// Startup and session hooks
// ---------------------------------------------------------------------------

/// Python's `_run_startup_auto_update` and the resume gate around it: call
/// before an interactive session starts (after the configured-profile
/// notice, before the agent is resolved). `resuming` is whether `-r` was
/// given. Never fails the launch.
pub async fn run_startup_auto_update(updater: &Updater, io: &mut Io, resuming: bool) {
    if resuming {
        if updater.should_defer_startup_auto_update_for_resume() {
            return;
        }
    } else {
        updater.clear_resume_auto_update_deferral();
    }
    if !updater.is_update_check_enabled() || !updater.is_auto_update_enabled() {
        return;
    }
    let version = updater.version.clone();
    let prog = updater.prog.clone();
    let (available, latest) = updater.get_cached_update_available();
    let Some(latest) = latest.filter(|_| available) else { return };
    if updater.is_installed_version_at_least(&latest) {
        return;
    }
    if updater.should_skip_after_failure(&latest) {
        updater.print(
            io,
            &format!(
                "Warning: Skipping automatic update to v{latest}; the last attempt did not \
                 complete. Run {prog} update to retry.\nContinuing with v{version}."
            ),
        );
        return;
    }
    if updater.should_announce_auto_update_default() {
        let acknowledged = updater.mark_auto_update_default_acknowledged();
        let mut message = format!(
            "dcode now updates automatically by default. v{latest} will be installed on the next \
             launch.\nTo opt out, set [update].auto_update = false in config.toml or \
             DEEPAGENTS_CODE_AUTO_UPDATE=0 (or run dcode --auto-update to toggle it off \
             now).\nContinuing with v{version} for now."
        );
        if !acknowledged {
            message.push_str(
                "\nNote: this acknowledgement could not be saved, so this message may appear \
                 again until you opt out or the state directory becomes writable.",
            );
        }
        updater.print(io, &message);
        return;
    }
    let output = {
        let Some(_lock) = updater.try_update_lock() else {
            updater.print(
                io,
                &format!(
                    "Another dcode session is updating to v{latest}; continuing with v{version}."
                ),
            );
            return;
        };
        let release_age = updater.format_release_age_parenthetical(&latest);
        updater.print(io, &format!("Updating dcode from v{version} to v{latest}{release_age}..."));
        if updater.env.get(DEBUG_UPDATE_ENV).is_some_and(|v| !v.is_empty()) {
            updater.print(io, "Skipped update install (debug mode).");
            return;
        }
        if let Some(path) = updater.create_update_log_file() {
            updater.print(io, &format!("Update log: {}", format_log_follow_command(&path)));
        }
        perform_upgrade().1
    };
    let persisted = updater.mark_startup_failed(&latest);
    let needs_pre = updater.release_requires_prereleases(&latest).await;
    let cmd =
        updater.upgrade_command(needs_pre.then_some(true), needs_pre.then_some(latest.as_str()));
    let detail =
        if output.is_empty() { String::new() } else { format!(": {}", first_chars(&output, 200)) };
    let mut message =
        format!("Auto-update failed{detail}\nRun manually: {cmd}\nContinuing with v{version}.");
    if !persisted {
        message.push_str(UNPERSISTED_FAILURE_NOTE);
    }
    updater.print(io, &message);
}

/// Python's `_check_for_updates` phase 1 (the TUI's background check): the
/// latest version when an update is available and update checks are on.
/// `periodic` bypasses the cache, as the in-session recheck does.
pub async fn background_update_check(updater: &Updater, periodic: bool) -> Option<String> {
    if !updater.is_update_check_enabled() {
        return None;
    }
    let (available, latest) = updater.is_update_available(periodic, None).await;
    let latest = latest?;
    (available && !updater.is_installed_version_at_least(&latest)).then_some(latest)
}

/// The update banner Python prints after an interactive session exits, for
/// the version `background_update_check` found.
pub fn print_exit_update_banner(updater: &Updater, io: &mut Io, latest: &str) {
    if updater.is_installed_version_at_least(latest) || !updater.should_notify_update(latest) {
        return;
    }
    let version = &updater.version;
    let release_age = updater.format_release_age_parenthetical(latest);
    let installed_age = updater.format_installed_age_suffix(version);
    Updater::print_soft(io, "");
    updater.print(
        io,
        &format!(
            "Update available: v{latest}{release_age}. Currently installed: {version}{installed_age}."
        ),
    );
    updater.print(io, &format!("Run: {}", updater.upgrade_command(None, None)));
    if !updater.is_auto_update_enabled() {
        updater.print(io, "Enable auto-updates: dcode --auto-update");
    }
    updater.mark_update_notified(latest);
}
