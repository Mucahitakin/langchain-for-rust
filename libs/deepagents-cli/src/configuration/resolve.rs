//! Providers, coercion and the ranked resolver, Python's
//! `configuration/providers.py`, `provider.py`, `resolver.py`, `types.py` and
//! the bounded readers of `config_manifest.py`.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::theme::{ThemeRegistry, resolve_terminal_mapping, resolve_theme_name};
use super::value::{PyValue, parse_toml};
use super::{
    AUTO_CLASSIFIER_TIMEOUT_CEILING, AUTO_CLASSIFIER_TIMEOUT_FLOOR,
    AUTO_CLASSIFIER_TIMEOUT_SECONDS_DEFAULT, AUTO_NOTICE_VERSION, ConfigOption, DEFAULT_THEME,
    INHERIT_CLASSIFIER_MODEL, MCP_STARTUP_TIMEOUT_CEILING, MCP_STARTUP_TIMEOUT_FLOOR,
    MCP_STARTUP_TIMEOUT_SECONDS_DEFAULT, MCP_TOOL_TIMEOUT_CEILING, MCP_TOOL_TIMEOUT_FLOOR,
    MCP_TOOL_TIMEOUT_SECONDS_DEFAULT, MergeStrategy, OptionKind, dest_of, get_option,
};
use crate::args::Namespace;
use crate::env::{ENV_PREFIX, Env};
use crate::paths::py_repr;

/// Managed policy's rank, Python's `MANAGED_RANK`.
pub const MANAGED_RANK: i32 = 200;
/// The CLI tier's rank, Python's `CLI_RANK`.
pub const CLI_RANK: i32 = 300;
/// The environment's rank, Python's `ENVIRONMENT_RANK`.
pub const ENVIRONMENT_RANK: i32 = 400;
/// The user's `config.toml` rank, Python's `USER_RANK`.
pub const USER_RANK: i32 = 500;
/// The default's rank, Python's `DEFAULT_RANK`.
pub const DEFAULT_RANK: i32 = 1000;

/// Python's `SHADOWED_TABLE_SUFFIX`.
pub const SHADOWED_TABLE_SUFFIX: &str = "— every option under it falls back to its next source";
/// Python's `UNUSABLE_SOURCE_SUFFIX`.
pub const UNUSABLE_SOURCE_SUFFIX: &str = "— using defaults for every option it would have set";

/// Health of one configuration source, Python's `ProviderHealth`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderHealth {
    /// Read and parsed.
    Ok,
    /// No file at an authoritative path.
    Missing,
    /// No file at a guessed path.
    Indeterminate,
    /// Present but unreadable.
    Unreadable,
    /// Present but not valid TOML.
    Corrupt,
}

impl ProviderHealth {
    /// Python's `.value`.
    pub fn value(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::Missing => "MISSING",
            Self::Indeterminate => "INDETERMINATE",
            Self::Unreadable => "UNREADABLE",
            Self::Corrupt => "CORRUPT",
        }
    }
}

/// Health and display metadata for one provider, Python's `ProviderStatus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderStatus {
    /// Display label, such as `config.toml` or `env (OPENAI_API_KEY)`.
    pub name: String,
    /// The file it reads.
    pub path: Option<PathBuf>,
    /// Its health.
    pub health: ProviderHealth,
    /// Safe detail about a failure.
    pub detail: Option<String>,
    /// The validated URL a remote managed policy came from.
    pub remote_source: Option<String>,
}

impl ProviderStatus {
    /// A status with no detail.
    pub fn new(name: impl Into<String>, path: Option<PathBuf>, health: ProviderHealth) -> Self {
        Self { name: name.into(), path, health, detail: None, remote_source: None }
    }

    /// Python's `usable`: `OK` or `MISSING`.
    pub fn usable(&self) -> bool {
        matches!(self.health, ProviderHealth::Ok | ProviderHealth::Missing)
    }
}

/// One parsed TOML source, Python's `TomlSnapshot`.
#[derive(Debug, Clone, PartialEq)]
pub struct TomlSnapshot {
    /// The parsed table (a `PyValue::Dict`).
    pub data: PyValue,
    /// The source's health.
    pub status: ProviderStatus,
}

impl TomlSnapshot {
    /// Python's `TomlSnapshot.from_table`: an in-memory table, healthy.
    pub fn from_table(name: &str, data: PyValue) -> Self {
        let data = if data.is_dict() { data } else { PyValue::Dict(Vec::new()) };
        Self { data, status: ProviderStatus::new(name, None, ProviderHealth::Ok) }
    }

    /// Python's `TomlSnapshot.declaring_nothing`.
    pub fn declaring_nothing(name: &str) -> Self {
        Self::from_table(name, PyValue::Dict(Vec::new()))
    }

    /// The table, or `{}` when the source is unusable.
    pub fn table(&self) -> &[(String, PyValue)] {
        self.data.as_dict().unwrap_or(&[])
    }
}

/// Python's exception class name for an I/O error.
pub(crate) fn os_error_name(err: &std::io::Error) -> &'static str {
    match err.kind() {
        std::io::ErrorKind::NotFound => "FileNotFoundError",
        std::io::ErrorKind::PermissionDenied => "PermissionError",
        std::io::ErrorKind::IsADirectory => "IsADirectoryError",
        std::io::ErrorKind::NotADirectory => "NotADirectoryError",
        std::io::ErrorKind::TimedOut => "TimeoutError",
        std::io::ErrorKind::Interrupted => "InterruptedError",
        _ => "OSError",
    }
}

/// Reads one TOML file, Python's `TomlFileProvider.load`.
pub fn load_toml_file(name: &str, path: &Path) -> TomlSnapshot {
    let status = |health, detail: Option<String>| ProviderStatus {
        detail,
        ..ProviderStatus::new(name, Some(path.to_path_buf()), health)
    };
    let empty = PyValue::Dict(Vec::new());
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return TomlSnapshot { data: empty, status: status(ProviderHealth::Missing, None) };
        }
        Err(err) => {
            return TomlSnapshot {
                data: empty,
                status: status(ProviderHealth::Unreadable, Some(os_error_name(&err).into())),
            };
        }
    };
    let Ok(text) = String::from_utf8(bytes) else {
        return TomlSnapshot {
            data: empty,
            status: status(ProviderHealth::Corrupt, Some("not UTF-8 encoded".into())),
        };
    };
    match parse_toml(&text) {
        Ok(data) => TomlSnapshot { data, status: status(ProviderHealth::Ok, None) },
        Err(detail) => {
            TomlSnapshot { data: empty, status: status(ProviderHealth::Corrupt, Some(detail)) }
        }
    }
}

/// Python's `load_config_toml`: the table, or `{}` when absent or invalid.
pub fn load_config_table(path: &Path) -> PyValue {
    let snapshot = load_toml_file("config.toml", path);
    if snapshot.status.health == ProviderHealth::Ok {
        snapshot.data
    } else {
        PyValue::Dict(Vec::new())
    }
}

/// One provider's coerced result, Python's `Found`/`Unset`/`Invalid`.
#[derive(Debug, Clone, PartialEq)]
pub enum ProviderResult {
    /// A typed value.
    Found(PyValue),
    /// The source declares nothing.
    Unset,
    /// The source's value was rejected.
    Invalid(String),
}

/// One provider's result for an option, Python's `RankedProviderValue`.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedValue {
    /// The rank.
    pub rank: i32,
    /// Whether the tier survives the process.
    pub durable: bool,
    /// The provider's status.
    pub status: ProviderStatus,
    /// The result.
    pub result: ProviderResult,
    /// Warnings met inside the tier.
    pub diagnostics: Vec<String>,
}

impl RankedValue {
    fn new(rank: i32, durable: bool, status: ProviderStatus, result: ProviderResult) -> Self {
        Self { rank, durable, status, result, diagnostics: Vec::new() }
    }

    fn found(&self) -> Option<&PyValue> {
        match &self.result {
            ProviderResult::Found(value) => Some(value),
            _ => None,
        }
    }
}

/// A resolved value with rank-keyed provenance, Python's `ResolvedValue`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedValue {
    /// The effective value.
    pub value: PyValue,
    /// Leaf paths each rank contributed.
    pub provenance: BTreeMap<i32, BTreeSet<Vec<String>>>,
    /// Every tier's result.
    pub tier_health: BTreeMap<i32, ProviderResult>,
    /// Every tier's status.
    pub provider_status: BTreeMap<i32, ProviderStatus>,
    /// Tiers a durable stronger tier masked.
    pub masked_ranks: BTreeSet<i32>,
    /// The tiers that supplied the value.
    pub selected_ranks: Vec<i32>,
    /// Every tier's diagnostics.
    pub tier_diagnostics: BTreeMap<i32, Vec<String>>,
}

impl ResolvedValue {
    /// Contributing ranks in precedence order, Python's `ranks`.
    pub fn ranks(&self) -> Vec<i32> {
        if self.selected_ranks.is_empty() {
            self.provenance.keys().copied().collect()
        } else {
            self.selected_ranks.clone()
        }
    }

    /// The source label, Python's `_ranked_source`.
    pub fn source(&self) -> String {
        self.ranks()
            .iter()
            .filter_map(|rank| self.provider_status.get(rank).map(|s| s.name.clone()))
            .collect::<Vec<_>>()
            .join(" + ")
    }
}

/// Where configuration comes from for one resolution generation.
#[derive(Debug, Clone)]
pub struct ConfigSources<'a> {
    /// The managed policy snapshot.
    pub managed: TomlSnapshot,
    /// The user's `config.toml` snapshot.
    pub user: TomlSnapshot,
    /// The environment.
    pub env: &'a Env,
    /// The parsed command line, Python's installed `CliProvider`.
    pub cli: Option<&'a Namespace>,
    /// The working directory, for relative paths.
    pub cwd: PathBuf,
    /// The private state directory (`~/.deepagents/.state`).
    pub state_dir: Option<PathBuf>,
}

/// Python's `classify_env_bool`.
pub fn classify_env_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" | "" => Some(false),
        _ => None,
    }
}

/// Python's `is_env_truthy`.
pub fn is_env_truthy(env: &Env, name: &str) -> bool {
    env.get(name).and_then(classify_env_bool).unwrap_or(false)
}

/// Python's `managed_decided`.
pub fn managed_decided(source: &str) -> bool {
    source == "managed config" || source.starts_with("managed config + ")
}

fn is_valid_timeout(value: &PyValue, floor: f64, ceiling: f64) -> bool {
    matches!(value, PyValue::Float(f) if f.is_finite() && (floor..=ceiling).contains(f))
}

/// Python's `normalize_iso_datetime`.
pub fn normalize_iso_datetime(value: &PyValue) -> Option<String> {
    use chrono::{FixedOffset, NaiveDate, NaiveTime, TimeZone, Utc};
    let to_iso = |dt: chrono::DateTime<Utc>| {
        let micro = dt.timestamp_subsec_micros();
        if micro == 0 {
            dt.format("%Y-%m-%dT%H:%M:%S+00:00").to_string()
        } else {
            format!("{}.{micro:06}+00:00", dt.format("%Y-%m-%dT%H:%M:%S"))
        }
    };
    match value {
        PyValue::Datetime(dt) => {
            let date = dt.date?;
            let naive_date = NaiveDate::from_ymd_opt(
                i32::from(date.year),
                u32::from(date.month),
                u32::from(date.day),
            )?;
            let Some(time) = dt.time else {
                return Some(to_iso(Utc.from_utc_datetime(&naive_date.and_time(NaiveTime::MIN))));
            };
            let offset = dt.offset?;
            let naive_time = NaiveTime::from_hms_micro_opt(
                u32::from(time.hour),
                u32::from(time.minute),
                u32::from(time.second.unwrap_or(0)),
                time.nanosecond.unwrap_or(0) / 1000,
            )?;
            let seconds = match offset {
                toml_edit::Offset::Z => 0,
                toml_edit::Offset::Custom { minutes } => i32::from(minutes) * 60,
            };
            let tz = FixedOffset::east_opt(seconds)?;
            let local = tz.from_local_datetime(&naive_date.and_time(naive_time)).single()?;
            Some(to_iso(local.with_timezone(&Utc)))
        }
        PyValue::Str(text) => {
            let (naive, offset) = parse_python_isoformat(text.trim())?;
            match offset {
                Some(seconds) => {
                    let tz = FixedOffset::east_opt(seconds)?;
                    let local = tz.from_local_datetime(&naive).single()?;
                    Some(to_iso(local.with_timezone(&Utc)))
                }
                None => {
                    let date = parse_iso_date(text.trim())?;
                    Some(to_iso(Utc.from_utc_datetime(&date.and_time(NaiveTime::MIN))))
                }
            }
        }
        _ => None,
    }
}

fn parse_iso_date(text: &str) -> Option<chrono::NaiveDate> {
    let bytes = text.as_bytes();
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let (y, m, d) = if bytes.len() == 10 && bytes[4] == b'-' && bytes[7] == b'-' {
        (&text[..4], &text[5..7], &text[8..10])
    } else if bytes.len() == 8 && text.is_ascii() {
        (&text[..4], &text[4..6], &text[6..8])
    } else {
        return None;
    };
    if !(digits(y) && digits(m) && digits(d)) {
        return None;
    }
    chrono::NaiveDate::from_ymd_opt(y.parse().ok()?, m.parse().ok()?, d.parse().ok()?)
}

/// The subset of Python's `datetime.fromisoformat` the configuration accepts:
/// a date, optionally `T`/space and a time with an optional UTC offset.
fn parse_python_isoformat(text: &str) -> Option<(chrono::NaiveDateTime, Option<i32>)> {
    if !text.is_ascii() {
        return None;
    }
    let date_len = if text.len() >= 10 && text.as_bytes()[4] == b'-' { 10 } else { 8 };
    if text.len() < date_len {
        return None;
    }
    let date = parse_iso_date(&text[..date_len])?;
    let rest = &text[date_len..];
    if rest.is_empty() {
        return Some((date.and_time(chrono::NaiveTime::MIN), None));
    }
    let rest = rest.strip_prefix(['T', ' '])?;
    let (time_part, offset) = match rest.find(['+', '-', 'Z', 'z']) {
        Some(index) => (&rest[..index], Some(&rest[index..])),
        None => (rest, None),
    };
    let (clock, fraction) = match time_part.split_once(['.', ',']) {
        Some((clock, fraction)) => (clock, Some(fraction)),
        None => (time_part, None),
    };
    let fields: Vec<&str> = if clock.contains(':') {
        clock.split(':').collect()
    } else {
        clock.as_bytes().chunks(2).map(|c| std::str::from_utf8(c).unwrap_or("")).collect()
    };
    if fields.is_empty() || fields.len() > 3 || fields.iter().any(|f| f.len() != 2) {
        return None;
    }
    let number = |s: &str| -> Option<u32> {
        if s.bytes().all(|b| b.is_ascii_digit()) { s.parse().ok() } else { None }
    };
    let hour = number(fields[0])?;
    let minute = fields.get(1).map_or(Some(0), |f| number(f))?;
    let second = fields.get(2).map_or(Some(0), |f| number(f))?;
    let micro = match fraction {
        Some(f) if !f.is_empty() && f.bytes().all(|b| b.is_ascii_digit()) => {
            let padded = format!("{f:0<6}");
            padded[..6].parse().ok()?
        }
        Some(_) => return None,
        None => 0,
    };
    let time = chrono::NaiveTime::from_hms_micro_opt(hour, minute, second, micro)?;
    let offset = match offset {
        None => None,
        Some("Z" | "z") => Some(0),
        Some(raw) => {
            let sign = if raw.starts_with('-') { -1 } else { 1 };
            let body = &raw[1..];
            let parts: Vec<&str> = if body.contains(':') {
                body.split(':').collect()
            } else {
                body.as_bytes().chunks(2).map(|c| std::str::from_utf8(c).unwrap_or("")).collect()
            };
            if parts.is_empty() || parts.len() > 3 || parts.iter().any(|p| p.len() != 2) {
                return None;
            }
            let hours = number(parts[0])?;
            let minutes = parts.get(1).map_or(Some(0), |p| number(p))?;
            let seconds = parts.get(2).map_or(Some(0), |p| number(p))?;
            if hours >= 24 || minutes >= 60 || seconds >= 60 {
                return None;
            }
            Some(sign * i32::try_from(hours * 3600 + minutes * 60 + seconds).ok()?)
        }
    };
    Some((date.and_time(time), offset))
}

const MAX_DURATION_SECONDS: u128 = 86_399_999_999_999;

/// Python's `normalize_duration`.
pub fn normalize_duration(value: &PyValue) -> Option<String> {
    let text = value.as_str()?.trim().to_lowercase();
    let unit = text.chars().last()?;
    let seconds_per: u128 = match unit {
        's' => 1,
        'm' => 60,
        'h' => 3600,
        'd' => 86_400,
        'w' => 604_800,
        _ => return None,
    };
    let digits = &text[..text.len() - 1];
    if digits.is_empty()
        || digits.starts_with('0')
        || !digits.bytes().all(|b| b.is_ascii_digit())
        || digits.len() > MAX_DURATION_SECONDS.to_string().len()
    {
        return None;
    }
    let count: u128 = digits.parse().ok()?;
    (count * seconds_per <= MAX_DURATION_SECONDS).then(|| format!("{count}{unit}"))
}

fn is_bedrock_model_id(model_lower: &str) -> bool {
    let mut model = model_lower;
    for region in ["us.", "eu.", "apac.", "us-gov."] {
        if let Some(rest) = model.strip_prefix(region) {
            model = rest;
            break;
        }
    }
    match model.split_once('.') {
        Some((vendor, _)) => !vendor.is_empty() && vendor.chars().all(char::is_alphanumeric),
        None => false,
    }
}

/// Python's `parse_model_allowlist`.
///
/// # Errors
///
/// The `TypeError`/`ValueError` message.
pub fn parse_model_allowlist(value: &PyValue) -> Result<Vec<String>, String> {
    let PyValue::List(entries) = value else {
        return Err("expected a list of provider:model strings".into());
    };
    let mut allowed: Vec<String> = Vec::new();
    for entry in entries {
        let Some(raw) = entry.as_str().filter(|s| !s.trim().is_empty()) else {
            return Err("every entry must be a non-empty provider:model string".into());
        };
        let normalized = raw.trim();
        if is_bedrock_model_id(&normalized.to_lowercase()) {
            return Err(format!(
                "invalid model spec {}; bare Bedrock model IDs must be written as 'bedrock:{normalized}'",
                py_repr(raw)
            ));
        }
        if let Some(provider) = normalized.strip_suffix(":*") {
            let provider_stripped = provider.trim();
            if provider_stripped.is_empty() || provider_stripped.chars().any(char::is_whitespace) {
                return Err(format!(
                    "invalid model spec {}; a wildcard must name a provider as 'provider:*'",
                    py_repr(raw)
                ));
            }
            let canonical = format!("{provider_stripped}:*");
            if !allowed.contains(&canonical) {
                allowed.push(canonical);
            }
            continue;
        }
        if normalized.contains('*') {
            return Err(format!(
                "invalid model spec {}; '*' is only supported as a whole-provider wildcard ('provider:*')",
                py_repr(raw)
            ));
        }
        let parsed = normalized
            .split_once(':')
            .filter(|(p, m)| !p.is_empty() && !m.is_empty() && *p == p.trim() && *m == m.trim());
        let Some((provider, model)) = parsed else {
            return Err(format!("invalid model spec {}; expected provider:model", py_repr(raw)));
        };
        let canonical = format!("{provider}:{model}");
        if !allowed.contains(&canonical) {
            allowed.push(canonical);
        }
    }
    Ok(allowed)
}

/// Python's `_parse_interpreter_ptc`.
///
/// # Errors
///
/// The `ValueError` message.
pub fn parse_interpreter_ptc(raw: &PyValue) -> Result<PyValue, String> {
    match raw {
        PyValue::None | PyValue::Bool(false) => Ok(PyValue::Bool(false)),
        PyValue::Bool(true) => Err(
            "`interpreter_ptc` cannot be set to True; use 'safe', 'all', or an explicit list of tool names."
                .into(),
        ),
        PyValue::Str(text) => {
            let normalized = text.trim().to_lowercase();
            if normalized == "safe" || normalized == "all" {
                Ok(PyValue::Str(normalized))
            } else {
                Err(format!(
                    "Invalid `interpreter_ptc` string {}; expected 'safe', 'all', or a list of tool names.",
                    py_repr(text)
                ))
            }
        }
        PyValue::List(entries) => {
            if entries.is_empty() {
                return Ok(PyValue::Bool(false));
            }
            let mut names = Vec::new();
            for entry in entries {
                let Some(name) = entry.as_str().filter(|s| !s.trim().is_empty()) else {
                    return Err(format!(
                        "`interpreter_ptc` list entries must be non-empty strings; got {}.",
                        entry.py_repr()
                    ));
                };
                let cleaned = name.trim();
                if cleaned.to_lowercase() == "all" {
                    return Err("`interpreter_ptc` list entries cannot include 'all'; use 'all' as a standalone \
                                value or list explicit tool names (optionally with the 'safe' preset)."
                        .into());
                }
                names.push(PyValue::str(cleaned));
            }
            Ok(PyValue::List(names))
        }
        other => Err(format!(
            "`interpreter_ptc` must be False, 'safe', 'all', or a list of tool names; got {}.",
            other.type_name()
        )),
    }
}

/// Python's `parse_interpreter_tools` for `--interpreter-tools`.
fn parse_interpreter_tools(raw: &str) -> Result<PyValue, String> {
    let text = raw.trim();
    if text.is_empty() {
        return Err(
            "requires a value: 'safe', 'all', or a comma-separated list of tool names".into()
        );
    }
    let normalized = text.to_lowercase();
    if normalized == "safe" || normalized == "all" {
        return Ok(PyValue::Str(normalized));
    }
    let names: Vec<&str> = text.split(',').map(str::trim).filter(|t| !t.is_empty()).collect();
    if names.is_empty() {
        return Err("list must contain at least one non-empty tool name".into());
    }
    if names.iter().any(|n| n.to_lowercase() == "all") {
        return Err("'all' cannot be combined with other tools; use 'all' on its own or list explicit tool \
                    names (optionally with the 'safe' preset)"
            .into());
    }
    Ok(PyValue::List(names.into_iter().map(PyValue::str).collect()))
}

fn shell_list_value(list: Option<crate::shell::ShellAllowList>) -> PyValue {
    match list {
        None => PyValue::None,
        Some(list) => PyValue::List(list.names().into_iter().map(PyValue::str).collect()),
    }
}

fn resolve_skills_path(raw: &str, cwd: &Path, env: &Env) -> PathBuf {
    let expanded = if raw == "~" || raw.starts_with("~/") || raw.starts_with("~\\") {
        match env.home() {
            Some(home) => home.join(raw.get(2..).unwrap_or("")),
            None => PathBuf::from(raw),
        }
    } else {
        PathBuf::from(raw)
    };
    let absolute = if expanded.is_absolute() { expanded } else { cwd.join(expanded) };
    match std::fs::canonicalize(&absolute) {
        Ok(real) => strip_verbatim(real),
        Err(_) => crate::paths::normalize(&absolute),
    }
}

fn strip_verbatim(path: PathBuf) -> PathBuf {
    let text = path.display().to_string();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    match text.strip_prefix(r"\\?\") {
        Some(rest) => PathBuf::from(rest),
        None => path,
    }
}

/// Per-resolution context the coercers need.
struct CoerceCtx<'a> {
    cwd: &'a Path,
    env: &'a Env,
}

/// Python's `coerce_environment_value`.
pub fn coerce_environment_value(
    option: &ConfigOption,
    raw: &str,
    name: &str,
    env: &Env,
    cwd: &Path,
) -> ProviderResult {
    coerce_env(option, raw, name, &CoerceCtx { cwd, env })
}

fn coerce_env(option: &ConfigOption, raw: &str, name: &str, ctx: &CoerceCtx<'_>) -> ProviderResult {
    use ProviderResult::{Found, Invalid};
    let quoted = py_repr(raw);
    match option.kind {
        OptionKind::Bool | OptionKind::BoolModeDefault => match classify_env_bool(raw) {
            Some(value) => Found(PyValue::Bool(value)),
            None => Invalid(format!("Ignoring {name}={quoted} (expected bool)")),
        },
        OptionKind::BoolPresence => Found(PyValue::Bool(!raw.is_empty())),
        OptionKind::Str => Found(PyValue::str(raw)),
        OptionKind::NonEmptyStr => {
            let value = raw.trim();
            if value.is_empty() {
                Invalid(format!("Ignoring {name}={quoted} (expected non-empty string)"))
            } else {
                Found(PyValue::str(value))
            }
        }
        OptionKind::IsoDatetime => match normalize_iso_datetime(&PyValue::str(raw)) {
            Some(value) => Found(PyValue::Str(value)),
            None => Invalid(format!(
                "Ignoring {name}={quoted} (expected ISO 8601 date or aware datetime)"
            )),
        },
        OptionKind::DurationSeconds => match normalize_duration(&PyValue::str(raw)) {
            Some(value) => Found(PyValue::Str(value)),
            None => Invalid(format!("Ignoring {name}={quoted} (expected duration such as 7d)")),
        },
        OptionKind::ExtensionTrust => match parse_trust_policy(&PyValue::str(raw)) {
            Some(policy) => Found(PyValue::str(policy)),
            None => Invalid(format!("Ignoring {name}={quoted} (expected ask, always, or never)")),
        },
        OptionKind::LogLevel => {
            let level = raw.trim().to_uppercase();
            if LOG_LEVELS.contains(&level.as_str()) {
                Found(PyValue::Str(level))
            } else {
                Invalid(format!(
                    "Ignoring {name}={quoted} (expected one of {})",
                    LOG_LEVELS.join(", ")
                ))
            }
        }
        OptionKind::Int => match parse_py_int(raw) {
            Some(value) => Found(PyValue::Int(value)),
            None => Invalid(format!("Ignoring {name}={quoted} (expected int)")),
        },
        OptionKind::NonNegativeInt => match parse_py_int(raw) {
            Some(value) if value >= 0 => Found(PyValue::Int(value)),
            _ => Invalid(format!("Ignoring {name}={quoted} (expected int >= 0)")),
        },
        OptionKind::Float => match parse_py_float(raw) {
            Some(value) => Found(PyValue::Float(value)),
            None => Invalid(format!("Ignoring {name}={quoted} (expected number)")),
        },
        OptionKind::ShellList => match crate::shell::parse_shell_allow_list(Some(raw)) {
            Ok(list) => Found(shell_list_value(list)),
            Err(_) => Invalid(format!("Ignoring invalid {name}")),
        },
        OptionKind::SkillsDirs => {
            let separator = if cfg!(windows) { ';' } else { ':' };
            let dirs: Vec<PyValue> = raw
                .split(separator)
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .map(|p| PyValue::Path(resolve_skills_path(p, ctx.cwd, ctx.env)))
                .collect();
            Found(if dirs.is_empty() { PyValue::None } else { PyValue::List(dirs) })
        }
        OptionKind::Theme => Found(PyValue::str(raw)),
        OptionKind::CursorStyle => {
            if raw == "block" || raw == "underline" {
                Found(PyValue::str(raw))
            } else {
                Invalid(format!("Ignoring {name}={quoted} (expected 'block' or 'underline')"))
            }
        }
        OptionKind::ModelList | OptionKind::Ptc | OptionKind::Structured => {
            Invalid(format!("{} is not env-backed; ignoring {name}={quoted}", option.key))
        }
        OptionKind::StartupMode => {
            if matches!(raw, "manual" | "auto" | "yolo") {
                Found(PyValue::str(raw))
            } else {
                Invalid(format!("Ignoring {name}={quoted} (expected 'manual', 'auto', or 'yolo')"))
            }
        }
    }
}

/// Python's `LOG_LEVELS`, in order.
const LOG_LEVELS: [&str; 5] = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"];

/// Python's `int(raw.strip())`.
fn parse_py_int(raw: &str) -> Option<i64> {
    let text = raw.trim();
    let (sign, digits) = match text.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", text.strip_prefix('+').unwrap_or(text)),
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
    {
        return None;
    }
    let cleaned: String = digits.chars().filter(|c| *c != '_').collect();
    if !cleaned.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    format!("{sign}{cleaned}").parse().ok()
}

/// Python's `float(raw.strip())`.
fn parse_py_float(raw: &str) -> Option<f64> {
    let text = raw.trim();
    let lower = text.to_lowercase();
    let unsigned = lower.trim_start_matches(['+', '-']);
    if matches!(unsigned, "inf" | "infinity" | "nan") {
        return lower.replace("infinity", "inf").parse().ok();
    }
    if text.is_empty() || !text.chars().all(|c| c.is_ascii_digit() || "+-.eE_".contains(c)) {
        return None;
    }
    text.replace('_', "").parse().ok()
}

/// Python's `parse_trust_policy`.
fn parse_trust_policy(raw: &PyValue) -> Option<&'static str> {
    match raw.as_str()?.trim().to_lowercase().as_str() {
        "ask" => Some("ask"),
        "always" => Some("always"),
        "never" => Some("never"),
        _ => None,
    }
}

/// Python's `coerce_toml_value`.
pub fn coerce_toml_value(
    option: &ConfigOption,
    raw: &PyValue,
    source: &str,
    env: &Env,
    cwd: &Path,
) -> ProviderResult {
    coerce_toml(option, raw, source, &CoerceCtx { cwd, env })
}

fn coerce_toml(
    option: &ConfigOption,
    raw: &PyValue,
    source: &str,
    ctx: &CoerceCtx<'_>,
) -> ProviderResult {
    use ProviderResult::{Found, Invalid};
    let label = option.toml_path().unwrap_or_else(|| option.key.to_owned());
    if option.key == "threads.sort_order" {
        if let Some(text) = raw.as_str().filter(|t| matches!(*t, "created_at" | "updated_at")) {
            return Found(PyValue::str(text));
        }
        return Invalid(format!(
            "Ignoring {label}={} in {source} (expected 'created_at' or 'updated_at')",
            raw.py_repr()
        ));
    }
    match option.kind {
        OptionKind::Bool | OptionKind::BoolModeDefault | OptionKind::BoolPresence => {
            if let PyValue::Bool(b) = raw {
                return Found(PyValue::Bool(if option.invert_toml_bool { !b } else { *b }));
            }
        }
        OptionKind::Int => {
            if let PyValue::Int(i) = raw {
                return Found(PyValue::Int(*i));
            }
        }
        OptionKind::NonNegativeInt => {
            if let PyValue::Int(i) = raw
                && *i >= 0
            {
                return Found(PyValue::Int(*i));
            }
        }
        OptionKind::Float => match raw {
            #[allow(clippy::cast_precision_loss)]
            PyValue::Int(i) => return Found(PyValue::Float(*i as f64)),
            PyValue::Float(f) => return Found(PyValue::Float(*f)),
            _ => {}
        },
        OptionKind::Str => {
            if let PyValue::Str(text) = raw {
                return Found(PyValue::str(text.clone()));
            }
        }
        OptionKind::NonEmptyStr => {
            if let PyValue::Str(text) = raw
                && !text.trim().is_empty()
            {
                return Found(PyValue::str(text.trim()));
            }
        }
        OptionKind::IsoDatetime => {
            if let Some(value) = normalize_iso_datetime(raw) {
                return Found(PyValue::Str(value));
            }
        }
        OptionKind::DurationSeconds => {
            if let Some(value) = normalize_duration(raw) {
                return Found(PyValue::Str(value));
            }
        }
        OptionKind::ModelList => {
            return match parse_model_allowlist(raw) {
                Ok(list) => Found(PyValue::Tuple(list.into_iter().map(PyValue::Str).collect())),
                Err(message) => Invalid(format!("Ignoring {label} in {source}: {message}")),
            };
        }
        OptionKind::ExtensionTrust => {
            if let Some(policy) = parse_trust_policy(raw) {
                return Found(PyValue::str(policy));
            }
        }
        OptionKind::SkillsDirs => {
            if let PyValue::List(items) = raw {
                let dirs: Vec<PyValue> = items
                    .iter()
                    .filter_map(PyValue::as_str)
                    .filter(|p| !p.trim().is_empty())
                    .map(|p| PyValue::Path(resolve_skills_path(p, ctx.cwd, ctx.env)))
                    .collect();
                return Found(if dirs.is_empty() { PyValue::None } else { PyValue::List(dirs) });
            }
        }
        OptionKind::Ptc => {
            return match parse_interpreter_ptc(raw) {
                Ok(value) => Found(value),
                Err(message) => Invalid(format!("Ignoring {label} in {source}: {message}")),
            };
        }
        OptionKind::CursorStyle => {
            if let Some(text) = raw.as_str().filter(|t| matches!(*t, "block" | "underline")) {
                return Found(PyValue::str(text));
            }
            return Invalid(format!(
                "Ignoring {label}={} in {source} (expected 'block' or 'underline')",
                raw.py_repr()
            ));
        }
        OptionKind::StartupMode => {
            if let Some(text) = raw.as_str().filter(|t| matches!(*t, "manual" | "auto" | "yolo")) {
                return Found(PyValue::str(text));
            }
            return Invalid(format!(
                "Ignoring {label}={} in {source} (expected 'manual', 'auto', or 'yolo')",
                raw.py_repr()
            ));
        }
        OptionKind::Structured => return Found(raw.clone()),
        OptionKind::ShellList => {
            let parsed = match raw {
                PyValue::List(items) if items.iter().all(|i| i.as_str().is_some()) => {
                    let items: Vec<&str> = items.iter().filter_map(PyValue::as_str).collect();
                    Some(crate::shell::parse_shell_allow_list_items(&items))
                }
                PyValue::Str(text) => Some(crate::shell::parse_shell_allow_list(Some(text))),
                _ => None,
            };
            match parsed {
                Some(Ok(list)) => return Found(shell_list_value(list)),
                Some(Err(message)) => {
                    return Invalid(format!("Ignoring {label} in {source}: {message}"));
                }
                None => {}
            }
        }
        OptionKind::LogLevel | OptionKind::Theme => {}
    }
    Invalid(format!(
        "Ignoring {label}={} in {source} (expected {})",
        raw.py_repr(),
        option.type_label()
    ))
}

fn json_to_py(value: &serde_json::Value) -> PyValue {
    match value {
        serde_json::Value::Null => PyValue::None,
        serde_json::Value::Bool(b) => PyValue::Bool(*b),
        serde_json::Value::Number(n) => {
            n.as_i64().map_or_else(|| PyValue::Float(n.as_f64().unwrap_or(0.0)), PyValue::Int)
        }
        serde_json::Value::String(s) => PyValue::str(s.clone()),
        serde_json::Value::Array(items) => PyValue::List(items.iter().map(json_to_py).collect()),
        serde_json::Value::Object(map) => {
            PyValue::Dict(map.iter().map(|(k, v)| (k.clone(), json_to_py(v))).collect())
        }
    }
}

/// Resolves options against one [`ConfigSources`] generation, Python's
/// `ConfigResolver` built by `resolver_from_snapshots`.
#[derive(Debug)]
pub struct Resolver<'a> {
    sources: ConfigSources<'a>,
    themes: OnceCell<ThemeRegistry>,
    warned: RefCell<BTreeSet<String>>,
    warnings: RefCell<Vec<String>>,
}

impl<'a> Resolver<'a> {
    /// A resolver over these sources.
    pub fn new(sources: ConfigSources<'a>) -> Self {
        Self {
            sources,
            themes: OnceCell::new(),
            warned: RefCell::new(BTreeSet::new()),
            warnings: RefCell::new(Vec::new()),
        }
    }

    /// The sources.
    pub fn sources(&self) -> &ConfigSources<'a> {
        &self.sources
    }

    /// The theme registry: built-in themes plus `[themes.*]` from managed
    /// policy over `config.toml`, Python's `theme.get_registry()`.
    pub fn themes(&self) -> &ThemeRegistry {
        self.themes.get_or_init(|| {
            let section = get_option("display.themes").map(|opt| self.get(opt).value);
            ThemeRegistry::build(section.as_ref())
        })
    }

    /// `Warning: ...` lines Python prints to standard error while resolving
    /// (a CLI flag that lost to a stronger tier, or a rejected flag value),
    /// drained.
    pub fn take_warnings(&self) -> Vec<String> {
        std::mem::take(&mut *self.warnings.borrow_mut())
    }

    fn ctx(&self) -> CoerceCtx<'_> {
        CoerceCtx { cwd: &self.sources.cwd, env: self.sources.env }
    }

    fn toml_value(&self, option: &ConfigOption, snapshot: &TomlSnapshot, rank: i32) -> RankedValue {
        let status = snapshot.status.clone();
        let mut ranked = if option.kind == OptionKind::Theme {
            self.theme_toml_value(snapshot, rank)
        } else {
            let result = if !status.usable() || option.toml_keys.is_none() {
                ProviderResult::Unset
            } else {
                walk_toml(option, &snapshot.data, &status.name, &self.ctx())
            };
            RankedValue::new(rank, true, status.clone(), result)
        };
        if !status.usable() {
            let location =
                status.path.as_ref().map(|p| format!(" ({})", p.display())).unwrap_or_default();
            let detail = status.detail.as_ref().map(|d| format!(": {d}")).unwrap_or_default();
            ranked.diagnostics.insert(
                0,
                format!(
                    "Ignoring {}{location} — it is {}{detail} {UNUSABLE_SOURCE_SUFFIX}",
                    status.name,
                    status.health.value()
                ),
            );
        }
        ranked
    }

    fn theme_toml_value(&self, snapshot: &TomlSnapshot, rank: i32) -> RankedValue {
        let status = snapshot.status.clone();
        if !status.usable() {
            return RankedValue::new(rank, true, status, ProviderResult::Unset);
        }
        let Some(ui) = snapshot.data.get("ui") else {
            return RankedValue::new(rank, true, status, ProviderResult::Unset);
        };
        if !ui.is_dict() {
            let reason = format!(
                "[ui] in {} should be a table; got {} while resolving theme",
                status.name,
                ui.type_name()
            );
            return RankedValue::new(rank, true, status, ProviderResult::Invalid(reason));
        }
        let term_program = self.sources.env.get("TERM_PROGRAM").unwrap_or("").trim().to_owned();
        if let Some(resolved) = resolve_terminal_mapping(ui, &term_program, self.themes()) {
            let selected = ProviderStatus {
                name: format!("{} [ui.terminal_themes.{term_program}]", status.name),
                ..status
            };
            return RankedValue::new(
                rank,
                true,
                selected,
                ProviderResult::Found(PyValue::Str(resolved)),
            );
        }
        let saved = ui.get("theme");
        if let Some(resolved) = saved.and_then(|s| resolve_theme_name(s, self.themes())) {
            let selected = ProviderStatus { name: format!("{} [ui.theme]", status.name), ..status };
            return RankedValue::new(
                rank,
                true,
                selected,
                ProviderResult::Found(PyValue::Str(resolved)),
            );
        }
        if let Some(PyValue::Str(saved)) = saved {
            let reason = format!("Unknown theme '{saved}' in {}; ignoring it", status.name);
            return RankedValue::new(rank, true, status, ProviderResult::Invalid(reason));
        }
        RankedValue::new(rank, true, status, ProviderResult::Unset)
    }

    fn env_value(&self, option: &ConfigOption) -> RankedValue {
        let env = self.sources.env;
        if option.kind == OptionKind::Theme {
            let name = "DEEPAGENTS_CODE_THEME";
            let status = ProviderStatus::new(format!("env ({name})"), None, ProviderHealth::Ok);
            let result = match env.get(name) {
                None => ProviderResult::Unset,
                Some(raw) => match resolve_theme_name(&PyValue::str(raw), self.themes()) {
                    Some(resolved) => ProviderResult::Found(PyValue::Str(resolved)),
                    None => ProviderResult::Invalid(format!(
                        "Unknown theme '{raw}' in {name}; falling through"
                    )),
                },
            };
            return RankedValue::new(ENVIRONMENT_RANK, false, status, result);
        }
        let prefix_aware = |name: &str| -> String {
            let prefixed = if name.starts_with(ENV_PREFIX) {
                name.to_owned()
            } else {
                format!("{ENV_PREFIX}{name}")
            };
            if env.contains(&prefixed) { prefixed } else { name.to_owned() }
        };
        let mut names: Vec<String> = Vec::new();
        if let Some(var) = option.env_var {
            names.push(prefix_aware(var));
        }
        for fallback in option.fallback_env_vars {
            let name = if option.prefix_aware_fallbacks {
                prefix_aware(fallback)
            } else {
                (*fallback).to_owned()
            };
            if !names.contains(&name) {
                names.push(name);
            }
        }
        let mut status = ProviderStatus::new("environment", None, ProviderHealth::Ok);
        let mut last_invalid: Option<String> = None;
        let mut diagnostics: Vec<String> = Vec::new();
        for name in names {
            let Some(raw) = env.get(&name) else { continue };
            status.name = format!("env ({name})");
            if raw.trim().is_empty() {
                if option.empty_env_is_false {
                    return RankedValue::new(
                        ENVIRONMENT_RANK,
                        false,
                        status,
                        ProviderResult::Found(PyValue::Bool(false)),
                    );
                }
                if !raw.is_empty() {
                    let reason = format!(
                        "Ignoring {name}={} (whitespace-only; treated as unset)",
                        py_repr(raw)
                    );
                    diagnostics.push(reason.clone());
                    last_invalid = Some(reason);
                }
                continue;
            }
            match coerce_env(option, raw, &name, &self.ctx()) {
                ProviderResult::Found(value) => {
                    return RankedValue {
                        rank: ENVIRONMENT_RANK,
                        durable: false,
                        status,
                        result: ProviderResult::Found(value),
                        diagnostics,
                    };
                }
                ProviderResult::Invalid(reason) => {
                    diagnostics.push(reason.clone());
                    last_invalid = Some(reason);
                }
                ProviderResult::Unset => {}
            }
        }
        RankedValue {
            rank: ENVIRONMENT_RANK,
            durable: false,
            status,
            result: last_invalid.map_or(ProviderResult::Unset, ProviderResult::Invalid),
            diagnostics,
        }
    }

    fn cli_value(&self, option: &ConfigOption, ns: &Namespace) -> RankedValue {
        let status = ProviderStatus::new("CLI argument", None, ProviderHealth::Ok);
        let Some(spec) = option.cli else {
            return RankedValue::new(CLI_RANK, false, status, ProviderResult::Unset);
        };
        let is_true =
            |dest: &str| matches!(ns.values().get(dest), Some(serde_json::Value::Bool(true)));
        let result = if option.key == "startup.mode" {
            let companion = spec
                .companion_flags
                .iter()
                .find(|flag| is_true(&dest_of(flag)))
                .map(|flag| PyValue::str(flag.trim_start_matches('-')));
            match companion {
                Some(value) => ProviderResult::Found(value),
                None if is_true(&spec.dest_name()) => ProviderResult::Found(PyValue::str("auto")),
                None => ProviderResult::Unset,
            }
        } else {
            match ns.get(&spec.dest_name()) {
                None => ProviderResult::Unset,
                Some(raw) => self.coerce_cli(option, &json_to_py(raw), spec.flag),
            }
        };
        RankedValue::new(CLI_RANK, false, status, result)
    }

    fn coerce_cli(&self, option: &ConfigOption, raw: &PyValue, flag: &str) -> ProviderResult {
        if option.key == "threads.sort_order" {
            return match raw.as_str() {
                Some("created") => ProviderResult::Found(PyValue::str("created_at")),
                Some("updated") => ProviderResult::Found(PyValue::str("updated_at")),
                _ => ProviderResult::Invalid(format!(
                    "Ignoring {flag}={} (expected 'created' or 'updated')",
                    raw.py_repr()
                )),
            };
        }
        if option.kind == OptionKind::ShellList
            && let PyValue::Str(text) = raw
        {
            return coerce_env(option, text, flag, &self.ctx());
        }
        if option.kind == OptionKind::Ptc
            && let PyValue::Str(text) = raw
        {
            return match parse_interpreter_tools(text) {
                Err(reason) => {
                    ProviderResult::Invalid(format!("Ignoring {flag}={} ({reason})", py_repr(text)))
                }
                Ok(parsed) => coerce_toml(option, &parsed, flag, &self.ctx()),
            };
        }
        if option.kind == OptionKind::Structured
            && matches!(raw, PyValue::Dict(_) | PyValue::List(_))
        {
            return ProviderResult::Found(raw.clone());
        }
        if let PyValue::Str(text) = raw
            && text.trim().is_empty()
        {
            if option.key == "models.auto_classifier" {
                return ProviderResult::Found(PyValue::str(INHERIT_CLASSIFIER_MODEL));
            }
            if !text.is_empty() {
                return ProviderResult::Invalid(format!(
                    "Ignoring {flag}={} (whitespace-only; treated as unset)",
                    py_repr(text)
                ));
            }
            return ProviderResult::Unset;
        }
        coerce_toml(option, raw, flag, &self.ctx())
    }

    fn default_value(&self, option: &ConfigOption) -> RankedValue {
        let env = self.sources.env;
        let value = match option.kind {
            OptionKind::BoolModeDefault => PyValue::Bool(
                is_env_truthy(env, "DEEPAGENTS_CODE_DEBUG")
                    || is_env_truthy(env, "DEEPAGENTS_CODE_EXPERIMENTAL"),
            ),
            OptionKind::LogLevel => PyValue::str(if is_env_truthy(env, "DEEPAGENTS_CODE_DEBUG") {
                "DEBUG"
            } else {
                "INFO"
            }),
            OptionKind::Theme => PyValue::str(DEFAULT_THEME),
            _ => option.default.to_value(),
        };
        RankedValue::new(
            DEFAULT_RANK,
            true,
            ProviderStatus::new("default", None, ProviderHealth::Ok),
            ProviderResult::Found(value),
        )
    }

    fn provider_values(&self, option: &ConfigOption, excluded: &BTreeSet<i32>) -> Vec<RankedValue> {
        let mut values = Vec::new();
        let mut push = |rank: i32, make: &dyn Fn() -> RankedValue| {
            if !excluded.contains(&rank) {
                values.push(make());
            }
        };
        push(MANAGED_RANK, &|| self.toml_value(option, &self.sources.managed, MANAGED_RANK));
        if let Some(ns) = self.sources.cli {
            push(CLI_RANK, &|| self.cli_value(option, ns));
        }
        push(ENVIRONMENT_RANK, &|| self.env_value(option));
        push(USER_RANK, &|| self.toml_value(option, &self.sources.user, USER_RANK));
        push(DEFAULT_RANK, &|| self.default_value(option));
        values
    }

    /// Resolves one option, Python's `ConfigResolver.get`.
    pub fn get(&self, option: &ConfigOption) -> ResolvedValue {
        self.get_without_ranks(option, &BTreeSet::new())
    }

    /// Resolves one option without some tiers, Python's `get_without_ranks`.
    pub fn get_without_ranks(
        &self,
        option: &ConfigOption,
        excluded: &BTreeSet<i32>,
    ) -> ResolvedValue {
        let values = self.provider_values(option, excluded);
        let accumulating = option.merge_strategy != MergeStrategy::Replace;
        let effective: Vec<RankedValue> = if accumulating {
            values.iter().filter(|v| v.rank != DEFAULT_RANK).cloned().collect()
        } else {
            values.clone()
        };
        if let Some(resolved) = resolve_ranked(&effective, option.merge_strategy) {
            return resolved;
        }
        let mut with_fallback: Vec<RankedValue> =
            values.into_iter().filter(|v| v.rank != DEFAULT_RANK).collect();
        with_fallback.push(self.default_value(option));
        resolve_ranked(&with_fallback, option.merge_strategy).unwrap_or_else(|| ResolvedValue {
            value: option.default.to_value(),
            provenance: BTreeMap::new(),
            tier_health: BTreeMap::new(),
            provider_status: BTreeMap::new(),
            masked_ranks: BTreeSet::new(),
            selected_ranks: Vec::new(),
            tier_diagnostics: BTreeMap::new(),
        })
    }

    /// Records the CLI-tier warnings Python prints for this resolution,
    /// Python's `_emit_ranked_diagnostics` (the other diagnostics only reach
    /// Python's in-memory log buffer).
    pub fn emit_diagnostics(
        &self,
        option: &ConfigOption,
        resolved: &ResolvedValue,
        warn_masked_cli: bool,
    ) {
        match resolved.tier_health.get(&CLI_RANK) {
            Some(ProviderResult::Found(cli_value))
                if warn_masked_cli
                    && resolved.masked_ranks.contains(&CLI_RANK)
                    && !cli_value.py_eq(&resolved.value) =>
            {
                let flag = cli_supplied_flag(option, cli_value);
                let winner = resolved
                    .ranks()
                    .iter()
                    .min()
                    .and_then(|rank| resolved.provider_status.get(rank))
                    .map(|s| s.name.clone())
                    .unwrap_or_default();
                self.warn(
                    &format!("masked cli flag|{flag}|{winner}"),
                    format!(
                        "{flag} was ignored: {winner} takes precedence. Ask your administrator if this is unexpected."
                    ),
                );
            }
            Some(ProviderResult::Invalid(reason)) => {
                let flag = option
                    .cli
                    .map(|c| c.display_flags())
                    .or_else(|| option.cli_flag.map(str::to_owned))
                    .unwrap_or_else(|| option.key.to_owned());
                self.warn(&format!("rejected cli value|{flag}|{reason}"), reason.clone());
            }
            _ => {}
        }
    }

    fn warn(&self, key: &str, message: String) {
        if self.warned.borrow_mut().insert(key.to_owned()) {
            self.warnings.borrow_mut().push(format!("Warning: {message}"));
        }
    }

    /// Resolves and emits, returning `(value, source)`.
    fn value_and_source(
        &self,
        option: &ConfigOption,
        excluded: &BTreeSet<i32>,
    ) -> (ResolvedValue, PyValue, String) {
        let resolved = self.get_without_ranks(option, excluded);
        self.emit_diagnostics(option, &resolved, true);
        let value = resolved.value.clone();
        let source = resolved.source();
        (resolved, value, source)
    }
}

fn cli_supplied_flag(option: &ConfigOption, cli_value: &PyValue) -> String {
    let Some(spec) = option.cli else {
        return option.cli_flag.unwrap_or(option.key).to_owned();
    };
    for flag in spec.companion_flags {
        if cli_value.as_str() == Some(flag.trim_start_matches('-')) {
            return (*flag).to_owned();
        }
    }
    if *cli_value == PyValue::Bool(false) {
        return format!("--no-{}", spec.flag.trim_start_matches('-'));
    }
    spec.flag.to_owned()
}

fn walk_toml(
    option: &ConfigOption,
    data: &PyValue,
    source: &str,
    ctx: &CoerceCtx<'_>,
) -> ProviderResult {
    let Some(keys) = option.toml_keys else { return ProviderResult::Unset };
    let mut node = data;
    for (index, key) in keys.iter().enumerate() {
        let Some(table) = node.as_dict() else {
            return ProviderResult::Invalid(format!(
                "Ignoring {source} [{}]; expected a table, got {} {SHADOWED_TABLE_SUFFIX}",
                keys[..index].join("."),
                node.type_name()
            ));
        };
        match table.iter().find(|(k, _)| k == key) {
            Some((_, child)) => node = child,
            None => return ProviderResult::Unset,
        }
    }
    coerce_toml(option, node, source, ctx)
}

fn union_entries(value: &PyValue) -> Option<Vec<PyValue>> {
    match value {
        PyValue::Str(text) => Some(
            text.split(',').map(str::trim).filter(|s| !s.is_empty()).map(PyValue::str).collect(),
        ),
        PyValue::List(items) => Some(items.clone()),
        _ => None,
    }
}

fn union_lists(lower: Vec<PyValue>, higher: &[PyValue]) -> Vec<PyValue> {
    let mut union = lower;
    for item in higher {
        if !union.iter().any(|u| u.py_eq(item)) {
            union.push(item.clone());
        }
    }
    union
}

fn leaf_provenance(
    value: &PyValue,
    rank: i32,
    path: &[String],
    out: &mut BTreeMap<Vec<String>, i32>,
) {
    if let PyValue::Dict(items) = value {
        if items.is_empty() {
            if !path.is_empty() {
                out.insert(path.to_vec(), rank);
            }
            return;
        }
        for (key, child) in items {
            let mut child_path = path.to_vec();
            child_path.push(key.clone());
            leaf_provenance(child, rank, &child_path, out);
        }
        return;
    }
    out.insert(path.to_vec(), rank);
}

fn merge_ranked_tables(
    lower: &[(String, PyValue)],
    higher: &[(String, PyValue)],
    provenance: &mut BTreeMap<Vec<String>, i32>,
    higher_rank: i32,
    prefix: &[String],
) -> Vec<(String, PyValue)> {
    let mut merged = lower.to_vec();
    for (key, value) in higher {
        let mut path = prefix.to_vec();
        path.push(key.clone());
        let existing = merged.iter().position(|(k, _)| k == key);
        if let (Some(index), PyValue::Dict(higher_child)) = (existing, value)
            && let PyValue::Dict(lower_child) = &merged[index].1
        {
            let child = merge_ranked_tables(
                &lower_child.clone(),
                higher_child,
                provenance,
                higher_rank,
                &path,
            );
            merged[index].1 = PyValue::Dict(child);
            continue;
        }
        match existing {
            Some(index) => merged[index].1 = value.clone(),
            None => merged.push((key.clone(), value.clone())),
        }
        provenance.retain(|leaf, _| !(leaf.len() >= path.len() && leaf[..path.len()] == path[..]));
        leaf_provenance(value, higher_rank, &path, provenance);
    }
    merged
}

fn replace_with_strongest(found: &[&RankedValue], base: ResolvedValue) -> ResolvedValue {
    let winner = found[0];
    ResolvedValue {
        value: winner.found().cloned().unwrap_or(PyValue::None),
        provenance: BTreeMap::from([(winner.rank, BTreeSet::from([Vec::new()]))]),
        selected_ranks: vec![winner.rank],
        ..base
    }
}

/// Python's `resolve_ranked`.
fn resolve_ranked(providers: &[RankedValue], strategy: MergeStrategy) -> Option<ResolvedValue> {
    let mut ordered: Vec<&RankedValue> = providers.iter().collect();
    ordered.sort_by_key(|p| p.rank);
    let base = ResolvedValue {
        value: PyValue::None,
        provenance: BTreeMap::new(),
        tier_health: ordered.iter().map(|p| (p.rank, p.result.clone())).collect(),
        provider_status: ordered.iter().map(|p| (p.rank, p.status.clone())).collect(),
        masked_ranks: BTreeSet::new(),
        selected_ranks: Vec::new(),
        tier_diagnostics: ordered.iter().map(|p| (p.rank, p.diagnostics.clone())).collect(),
    };
    let found: Vec<&RankedValue> = ordered.into_iter().filter(|p| p.found().is_some()).collect();
    if found.is_empty() {
        return None;
    }
    match strategy {
        MergeStrategy::Union => {
            let entries: Vec<Option<Vec<PyValue>>> =
                found.iter().map(|p| p.found().and_then(union_entries)).collect();
            if entries.iter().any(Option::is_none) {
                return Some(replace_with_strongest(&found, base));
            }
            let mut union = Vec::new();
            for value in entries.into_iter().rev().flatten() {
                union = union_lists(union, &value);
            }
            Some(ResolvedValue {
                value: PyValue::List(union),
                provenance: found.iter().map(|p| (p.rank, BTreeSet::from([Vec::new()]))).collect(),
                selected_ranks: found.iter().map(|p| p.rank).collect(),
                ..base
            })
        }
        MergeStrategy::DeepMerge => {
            let weakest = found[found.len() - 1];
            let Some(PyValue::Dict(start)) = weakest.found() else {
                return Some(replace_with_strongest(&found, base));
            };
            let mut leaves = BTreeMap::new();
            leaf_provenance(&PyValue::Dict(start.clone()), weakest.rank, &[], &mut leaves);
            let mut merged = start.clone();
            for provider in found[..found.len() - 1].iter().rev() {
                let Some(PyValue::Dict(higher)) = provider.found() else {
                    return Some(replace_with_strongest(&found, base));
                };
                merged = merge_ranked_tables(&merged, higher, &mut leaves, provider.rank, &[]);
            }
            let mut provenance: BTreeMap<i32, BTreeSet<Vec<String>>> = BTreeMap::new();
            for (path, rank) in leaves {
                provenance.entry(rank).or_default().insert(path);
            }
            Some(ResolvedValue {
                value: PyValue::Dict(merged),
                provenance,
                selected_ranks: found.iter().map(|p| p.rank).collect(),
                ..base
            })
        }
        MergeStrategy::Replace => {
            let durable: Vec<i32> = found.iter().filter(|p| p.durable).map(|p| p.rank).collect();
            let masked: BTreeSet<i32> = found
                .iter()
                .filter(|p| !p.durable && durable.iter().any(|d| *d < p.rank))
                .map(|p| p.rank)
                .collect();
            let winner =
                found.iter().find(|p| !masked.contains(&p.rank)).copied().unwrap_or(found[0]);
            Some(ResolvedValue {
                value: winner.found().cloned().unwrap_or(PyValue::None),
                provenance: BTreeMap::from([(winner.rank, BTreeSet::from([Vec::new()]))]),
                masked_ranks: masked,
                selected_ranks: vec![winner.rank],
                ..base
            })
        }
    }
}

/// Resolves one option by key against `sources`; `None` for an unknown
/// key. The building block other commands use to read any manifest option.
pub fn resolve_option(sources: &ConfigSources<'_>, key: &str) -> Option<ResolvedValue> {
    let option = get_option(key)?;
    Some(Resolver::new(sources.clone()).get(option))
}

/// The effective value and source label of one option by key, Python's
/// `(_resolve_option(...).value, _ranked_source(...))`.
pub fn resolve_option_value(sources: &ConfigSources<'_>, key: &str) -> Option<(PyValue, String)> {
    resolve_option(sources, key).map(|r| {
        let source = r.source();
        (r.value, source)
    })
}

/// Python's `resolve_auto_classifier_model_with_source`: `(spec, source)`.
pub fn resolve_auto_classifier_model_with_source(
    resolver: &Resolver<'_>,
) -> (Option<String>, String) {
    let Some(option) = get_option("models.auto_classifier") else {
        return (None, "default".into());
    };
    let strip = |value: &PyValue| {
        value.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned)
    };
    let (resolved, value, source) = resolver.value_and_source(option, &BTreeSet::new());
    if managed_decided(&source) {
        return (strip(&value), source);
    }
    if resolved.ranks().contains(&CLI_RANK) {
        if value.as_str() == Some(INHERIT_CLASSIFIER_MODEL) {
            return (None, source);
        }
        return (strip(&value), source);
    }
    let env = resolver.sources.env;
    let mut names: Vec<String> = Vec::new();
    if let Some(var) = option.env_var {
        let prefixed = format!("{ENV_PREFIX}{var}");
        names.push(if !var.starts_with(ENV_PREFIX) && env.contains(&prefixed) {
            prefixed
        } else {
            var.to_owned()
        });
    }
    names.extend(option.fallback_env_vars.iter().map(|s| (*s).to_owned()));
    for name in names {
        let Some(raw) = env.get(&name) else { continue };
        if raw.trim().is_empty() {
            return (None, format!("env ({name})"));
        }
        break;
    }
    let (_, value, source) = resolver.value_and_source(option, &BTreeSet::from([MANAGED_RANK]));
    (strip(&value), source)
}

/// Python's `resolve_auto_classifier_timeout_with_source`.
pub fn resolve_auto_classifier_timeout_with_source(resolver: &Resolver<'_>) -> (f64, String) {
    let default = (AUTO_CLASSIFIER_TIMEOUT_SECONDS_DEFAULT, "default".to_owned());
    let Some(option) = get_option("models.auto_classifier_timeout") else { return default };
    let valid = |v: &PyValue| {
        is_valid_timeout(v, AUTO_CLASSIFIER_TIMEOUT_FLOOR, AUTO_CLASSIFIER_TIMEOUT_CEILING)
    };
    let accept = |v: &PyValue, s: String| match v {
        PyValue::Float(f) if valid(v) => Some((*f, s)),
        _ => None,
    };
    let (_, value, source) = resolver.value_and_source(option, &BTreeSet::new());
    if let Some(ok) = accept(&value, source.clone()) {
        return ok;
    }
    let managed_rejected = managed_decided(&source);
    let mut source = source;
    if managed_rejected {
        let (_, v, s) = resolver.value_and_source(option, &BTreeSet::from([MANAGED_RANK]));
        if let Some(ok) = accept(&v, s.clone()) {
            return ok;
        }
        source = s;
    }
    if source.starts_with("env (") && source.ends_with(')') {
        let excluded = if managed_rejected {
            BTreeSet::from([MANAGED_RANK, ENVIRONMENT_RANK])
        } else {
            BTreeSet::from([ENVIRONMENT_RANK])
        };
        let (_, v, s) = resolver.value_and_source(option, &excluded);
        if let Some(ok) = accept(&v, s) {
            return ok;
        }
    }
    default
}

fn bounded_timeout(
    resolver: &Resolver<'_>,
    key: &str,
    default: f64,
    floor: f64,
    ceiling: f64,
) -> (f64, String) {
    let Some(option) = get_option(key) else { return (default, "default".into()) };
    let mut excluded: BTreeSet<i32> = BTreeSet::new();
    loop {
        let (resolved, value, source) = resolver.value_and_source(option, &excluded);
        if let PyValue::Float(f) = value
            && is_valid_timeout(&value, floor, ceiling)
        {
            return (f, source);
        }
        let ranks = resolved.ranks();
        if source == "default" || ranks.is_empty() {
            return (default, "default".into());
        }
        excluded.extend(ranks);
    }
}

/// Python's `resolve_mcp_tool_timeout_with_source`.
pub fn resolve_mcp_tool_timeout_with_source(resolver: &Resolver<'_>) -> (f64, String) {
    bounded_timeout(
        resolver,
        "mcp.tool_timeout",
        MCP_TOOL_TIMEOUT_SECONDS_DEFAULT,
        MCP_TOOL_TIMEOUT_FLOOR,
        MCP_TOOL_TIMEOUT_CEILING,
    )
}

/// Python's `resolve_mcp_startup_timeout_with_source`.
pub fn resolve_mcp_startup_timeout_with_source(resolver: &Resolver<'_>) -> (f64, String) {
    bounded_timeout(
        resolver,
        "mcp.startup_timeout",
        MCP_STARTUP_TIMEOUT_SECONDS_DEFAULT,
        MCP_STARTUP_TIMEOUT_FLOOR,
        MCP_STARTUP_TIMEOUT_CEILING,
    )
}

/// Python's `has_auto_mode_notice`.
fn has_auto_mode_notice(state_dir: Option<&Path>) -> bool {
    let Some(dir) = state_dir else { return false };
    let Ok(text) = std::fs::read_to_string(dir.join("approval.json")) else { return false };
    let Ok(serde_json::Value::Object(data)) = serde_json::from_str::<serde_json::Value>(&text)
    else {
        return false;
    };
    data.get("auto_notice_shown") == Some(&serde_json::Value::Bool(true))
        && data.get("auto_notice_version").and_then(serde_json::Value::as_str)
            == Some(AUTO_NOTICE_VERSION)
}

/// Python's `resolve_startup_mode_with_source`.
pub fn resolve_startup_mode_with_source(resolver: &Resolver<'_>) -> (String, String) {
    let Some(option) = get_option("startup.mode") else {
        return ("manual".into(), "default".into());
    };
    let (_, value, source) = resolver.value_and_source(option, &BTreeSet::new());
    let PyValue::Str(value) = value else { return ("manual".into(), "default".into()) };
    if source != "default" {
        return (value, source);
    }
    let startup = resolver.sources.user.data.get("startup");
    if let Some(startup) = startup
        && startup.is_dict()
        && startup.get("mode").is_some_and(|m| *m != PyValue::None)
    {
        return (value, source);
    }
    let Some(recent_option) = get_option("startup.recent") else { return (value, source) };
    let (_, recent, recent_source) = resolver.value_and_source(recent_option, &BTreeSet::new());
    if let PyValue::Str(recent) = recent {
        let restorable = match recent.as_str() {
            "manual" => true,
            "auto" => has_auto_mode_notice(resolver.sources.state_dir.as_deref()),
            _ => false,
        };
        if restorable {
            return (recent, recent_source);
        }
    }
    (value, source)
}

/// Python's `resolve_read_project_dotenv` (without a global `.env` tier).
pub fn resolve_read_project_dotenv(resolver: &Resolver<'_>) -> bool {
    let Some(option) = get_option("startup.read_project_dotenv") else { return true };
    let (_, value, source) = resolver.value_and_source(option, &BTreeSet::new());
    if source.starts_with("managed") || source.starts_with("env (") || source == "config.toml" {
        return value.truthy();
    }
    option.default.to_value().truthy()
}

/// One TOML tier's result for an option, Python's `ranked_toml_value(...)
/// .result` on a healthy snapshot.
pub(crate) fn toml_tier_result(
    option: &ConfigOption,
    data: &PyValue,
    source: &str,
    env: &Env,
    cwd: &Path,
) -> ProviderResult {
    walk_toml(option, data, source, &CoerceCtx { cwd, env })
}
