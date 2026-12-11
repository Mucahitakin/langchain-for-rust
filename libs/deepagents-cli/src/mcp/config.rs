//! MCP config files: `${VAR}` interpolation (Python's `mcp_config.py`), shape
//! validation, loading with Python's JSON diagnostics, discovery of the
//! user and project `.mcp.json` files, and merging (the config half of
//! `mcp_tools.py`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use super::pyjson;
use crate::env::Env;
use crate::paths::{Paths, py_repr};

/// Transports of remote servers, Python's `_SUPPORTED_REMOTE_TYPES`.
pub const SUPPORTED_REMOTE_TYPES: [&str; 2] = ["sse", "http"];

/// Smallest per-server discovery deadline.
pub const MCP_STARTUP_TIMEOUT_FLOOR: f64 = 1.0;
/// Largest per-server discovery deadline.
pub const MCP_STARTUP_TIMEOUT_CEILING: f64 = 600.0;
/// Default discovery deadline, Python's `MCP_STARTUP_TIMEOUT_SECONDS_DEFAULT`.
pub const MCP_STARTUP_TIMEOUT_SECONDS_DEFAULT: f64 = 30.0;
/// Default MCP tool-call deadline, Python's `MCP_TOOL_TIMEOUT_SECONDS_DEFAULT`.
pub const MCP_TOOL_TIMEOUT_SECONDS_DEFAULT: f64 = 120.0;
/// Smallest MCP tool-call deadline.
pub const MCP_TOOL_TIMEOUT_FLOOR: f64 = 1.0;
/// Largest MCP tool-call deadline.
pub const MCP_TOOL_TIMEOUT_CEILING: f64 = 900.0;

/// `DEEPAGENTS_CODE_MCP_STARTUP_TIMEOUT`.
pub const MCP_STARTUP_TIMEOUT_ENV: &str = "DEEPAGENTS_CODE_MCP_STARTUP_TIMEOUT";
/// `DEEPAGENTS_CODE_MCP_TOOL_TIMEOUT`.
pub const MCP_TOOL_TIMEOUT_ENV: &str = "DEEPAGENTS_CODE_MCP_TOOL_TIMEOUT";

static SERVER_NAME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9_-]+$").unwrap_or_else(|_| unreachable!()));
static ENV_REF_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^{}]*))?\}").unwrap_or_else(|_| unreachable!())
});

/// Whether a server name is path-safe, Python's `_SERVER_NAME_RE`.
pub fn is_safe_server_name(name: &str) -> bool {
    SERVER_NAME_RE.is_match(name)
}

// ---------------------------------------------------------------------------
// Python value helpers
// ---------------------------------------------------------------------------

/// Python's `type(value).__name__` for a JSON value.
pub fn py_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python's truthiness of a JSON value.
pub fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `repr` of a JSON value (as a parsed Python object).
pub fn py_repr_value(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => py_number(n),
        Value::String(s) => py_repr(s),
        Value::Array(items) => {
            format!("[{}]", items.iter().map(py_repr_value).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", py_repr(k), py_repr_value(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python's `str` of a JSON value.
pub fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => py_repr_value(other),
    }
}

fn py_number(n: &serde_json::Number) -> String {
    if let Some(f) = n.as_f64().filter(|_| n.is_f64()) {
        let text = format!("{f:?}");
        if text.contains('e') {
            // Python spells exponents with a sign and two digits.
            let (mantissa, exp) = text.split_once('e').unwrap_or((&text, "0"));
            let (sign, digits) = exp.strip_prefix('-').map_or(("+", exp), |d| ("-", d));
            return format!("{mantissa}e{sign}{digits:0>2}");
        }
        text
    } else {
        n.to_string()
    }
}

/// Python's `format(value, "g")` for the numbers of messages.
pub fn py_g(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e16 {
        format!("{value:.0}")
    } else {
        let text = format!("{value}");
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

// ---------------------------------------------------------------------------
// `${VAR}` interpolation, Python's `mcp_config.py`
// ---------------------------------------------------------------------------

/// Python's `_interpolate_env`.
///
/// # Errors
///
/// Python's `RuntimeError` messages: an unset variable without a default,
/// or a malformed `${...}` reference.
pub fn interpolate_env(value: &str, field: &str, env: &Env) -> Result<String, String> {
    let spans: Vec<(usize, usize)> =
        ENV_REF_RE.find_iter(value).map(|m| (m.start(), m.end())).collect();
    for (brace, _) in value.match_indices("${") {
        if !spans.iter().any(|(start, end)| *start <= brace && brace < *end) {
            return Err(format!(
                "{field} contains a malformed '${{...}}' reference. Use '${{VAR}}' or \
                 '${{VAR:-default}}'."
            ));
        }
    }
    let mut out = String::with_capacity(value.len());
    let mut last = 0;
    for caps in ENV_REF_RE.captures_iter(value) {
        let Some(whole) = caps.get(0) else { continue };
        out.push_str(&value[last..whole.start()]);
        last = whole.end();
        let name = caps.get(1).map_or("", |m| m.as_str());
        let default = caps.get(2).map(|m| m.as_str());
        let resolved = env.get(name);
        match (resolved, default) {
            (Some(v), _) if !v.is_empty() => out.push_str(v),
            (_, Some(d)) => out.push_str(d),
            (Some(v), None) => out.push_str(v),
            (None, None) => {
                return Err(format!(
                    "{field} references unset env var {name}. Set {name} in the environment or \
                     provide a default."
                ));
            }
        }
    }
    out.push_str(&value[last..]);
    Ok(out)
}

const DISPLAY_SECRET_NAME_MARKERS: [&str; 8] =
    ["KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH", "COOKIE"];

/// Python's `preview_env_interpolation`: never fails; secret-looking names
/// render as `<VAR>`, unset ones as `<unset VAR>`.
pub fn preview_env_interpolation(value: &str, env: &Env) -> String {
    ENV_REF_RE
        .replace_all(value, |caps: &regex::Captures<'_>| {
            let name = caps.get(1).map_or("", |m| m.as_str());
            if DISPLAY_SECRET_NAME_MARKERS.iter().any(|m| name.to_uppercase().contains(m)) {
                return format!("<{name}>");
            }
            let default = caps.get(2).map(|m| m.as_str());
            match (env.get(name), default) {
                (Some(v), _) if !v.is_empty() => v.to_owned(),
                (_, Some(d)) => d.to_owned(),
                (Some(v), None) => v.to_owned(),
                (None, None) => format!("<unset {name}>"),
            }
        })
        .into_owned()
}

/// The config error kinds of Python (`TypeError`, `ValueError`,
/// `RuntimeError`), with their messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// Python's `TypeError`.
    Type(String),
    /// Python's `ValueError`.
    Value(String),
    /// Python's `RuntimeError`.
    Runtime(String),
}

impl ConfigError {
    /// The message, Python's `str(exc)`.
    pub fn message(&self) -> &str {
        match self {
            Self::Type(m) | Self::Value(m) | Self::Runtime(m) => m,
        }
    }
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

fn resolve_string(value: &Value, field: &str, env: &Env) -> Result<String, ConfigError> {
    let Value::String(text) = value else {
        return Err(ConfigError::Type(format!(
            "{field} must be a string, got {}",
            py_type_name(value)
        )));
    };
    interpolate_env(text, field, env).map_err(ConfigError::Runtime)
}

/// Python's `resolve_mcp_server_env`: a copy of the server with `${VAR}`
/// references of `command`, `url`, `args`, `env`, `headers` and `oauth`
/// resolved.
///
/// # Errors
///
/// Python's `TypeError`, `RuntimeError` and `ValueError` messages.
pub fn resolve_mcp_server_env(
    server_name: &str,
    server: &Map<String, Value>,
    env: &Env,
) -> Result<Map<String, Value>, ConfigError> {
    let mut resolved = server.clone();
    let prefix = format!("mcpServers.{server_name}");
    for name in ["command", "url"] {
        if let Some(value) = resolved.get(name) {
            let text = resolve_string(value, &format!("{prefix}.{name}"), env)?;
            resolved.insert(name.into(), Value::String(text));
        }
    }
    if let Some(args) = resolved.get("args") {
        let Value::Array(items) = args else {
            return Err(ConfigError::Type(format!(
                "{prefix}.args must be a list, got {}",
                py_type_name(args)
            )));
        };
        let mut out = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            out.push(Value::String(resolve_string(item, &format!("{prefix}.args[{index}]"), env)?));
        }
        resolved.insert("args".into(), Value::Array(out));
    }
    for name in ["env", "headers", "oauth"] {
        let Some(values) = resolved.get(name) else { continue };
        let Value::Object(map) = values else {
            return Err(ConfigError::Type(format!(
                "{prefix}.{name} must be a dictionary, got {}",
                py_type_name(values)
            )));
        };
        let mut out = Map::new();
        for (key, value) in map {
            out.insert(
                key.clone(),
                Value::String(resolve_string(value, &format!("{prefix}.{name}.{key}"), env)?),
            );
        }
        resolved.insert(name.into(), Value::Object(out));
    }
    validate_slack_oauth_config(server_name, &resolved)?;
    Ok(resolved)
}

/// Python's `urlparse(url).hostname`.
pub fn url_hostname(url: &str) -> Option<String> {
    let parsed = url::Url::parse(url).ok()?;
    parsed.host_str().map(|h| h.trim_start_matches('[').trim_end_matches(']').to_lowercase())
}

fn validate_slack_oauth_config(
    server_name: &str,
    server: &Map<String, Value>,
) -> Result<(), ConfigError> {
    let Some(oauth) = server.get("oauth") else { return Ok(()) };
    let prefix = format!("mcpServers.{server_name}.oauth");
    let Value::Object(oauth) = oauth else {
        return Err(ConfigError::Type(format!("{prefix} must be a dictionary")));
    };
    if oauth.keys().any(|k| k != "client_id" && k != "client_secret")
        || !oauth.contains_key("client_id")
    {
        return Err(ConfigError::Value(format!(
            "{prefix} requires client_id and supports only an optional client_secret"
        )));
    }
    for (name, value) in oauth {
        let ok = value.as_str().is_some_and(|v| {
            !v.trim().is_empty() && !v.chars().any(|c| (c as u32) < 0x20 || c as u32 == 0x7f)
        });
        if !ok {
            return Err(ConfigError::Value(format!(
                "{prefix}.{name} must be a non-empty string without control characters"
            )));
        }
    }
    let host = server.get("url").and_then(Value::as_str).and_then(url_hostname);
    let slack = host.is_some_and(|h| h == "slack.com" || h.ends_with(".slack.com"));
    if server.get("auth").and_then(Value::as_str) != Some("oauth") || !slack {
        return Err(ConfigError::Value(format!(
            "{prefix} is supported only for Slack servers with auth: oauth"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Validation, Python's `_validate_server_config`
// ---------------------------------------------------------------------------

/// Python's `_resolve_server_type`, as `str()` of the value.
pub fn resolve_server_type(server: &Map<String, Value>) -> String {
    let declared = server
        .get("type")
        .filter(|v| py_truthy(v))
        .or_else(|| server.get("transport"))
        .filter(|v| !v.is_null());
    if let Some(value) = declared {
        let text = py_str(value);
        return match text.as_str() {
            "streamable_http" | "streamable-http" if value.is_string() => "http".into(),
            _ => text,
        };
    }
    if server.contains_key("url") { "http".into() } else { "stdio".into() }
}

/// Python's `_validate_server_config`.
///
/// # Errors
///
/// Python's `TypeError` and `ValueError` messages.
pub fn validate_server_config(server_name: &str, server: &Value) -> Result<(), ConfigError> {
    if !is_safe_server_name(server_name) {
        return Err(ConfigError::Value(format!(
            "Invalid server name {}: server names must contain only alphanumerics, hyphens, and \
             underscores.",
            py_repr(server_name)
        )));
    }
    let Value::Object(cfg) = server else {
        return Err(ConfigError::Type(format!(
            "Server '{server_name}' config must be a dictionary"
        )));
    };
    if cfg.get("skillOnly").is_some_and(|v| !v.is_boolean()) {
        return Err(ConfigError::Type(format!(
            "Server '{server_name}' 'skillOnly' must be a boolean"
        )));
    }
    if let Some(value) = cfg.get("startupTimeout") {
        validate_startup_timeout(server_name, value)?;
    }
    let server_type = resolve_server_type(cfg);
    let is_type_value = |v: &Value| v.is_string();
    let declared_is_string = cfg
        .get("type")
        .filter(|v| py_truthy(v))
        .or_else(|| cfg.get("transport"))
        .is_none_or(is_type_value);
    if declared_is_string && SUPPORTED_REMOTE_TYPES.contains(&server_type.as_str()) {
        if !cfg.contains_key("url") {
            return Err(ConfigError::Value(format!(
                "Server '{server_name}' with type '{server_type}' missing required 'url' field"
            )));
        }
        if cfg.contains_key("command") {
            return Err(ConfigError::Value(format!(
                "Server '{server_name}' has type '{server_type}' (remote) but also declares a \
                 'command' field. Remove 'command' or set `\"type\": \"stdio\"`."
            )));
        }
        match cfg.get("headers") {
            None | Some(Value::Null) => {}
            Some(Value::Object(headers)) => {
                for (name, value) in headers {
                    if !value.is_string() {
                        return Err(ConfigError::Type(format!(
                            "Server '{server_name}' header {} must be a string, got {}",
                            py_repr(name),
                            py_type_name(value)
                        )));
                    }
                }
            }
            Some(_) => {
                return Err(ConfigError::Type(format!(
                    "Server '{server_name}' 'headers' must be a dictionary"
                )));
            }
        }
    } else if declared_is_string && server_type == "stdio" {
        if !cfg.contains_key("command") {
            return Err(ConfigError::Value(format!(
                "Server '{server_name}' missing required 'command' field"
            )));
        }
        if cfg.contains_key("url") {
            return Err(ConfigError::Value(format!(
                "Server '{server_name}' has type 'stdio' but also declares a 'url' field. Remove \
                 'url' or set `\"type\": \"http\"` (or `\"sse\"`) for a remote server."
            )));
        }
        if cfg.get("args").is_some_and(|v| !v.is_array()) {
            return Err(ConfigError::Type(format!("Server '{server_name}' 'args' must be a list")));
        }
        if cfg.get("env").is_some_and(|v| !v.is_object()) {
            return Err(ConfigError::Type(format!(
                "Server '{server_name}' 'env' must be a dictionary"
            )));
        }
    } else {
        return Err(ConfigError::Value(format!(
            "Server '{server_name}' has an unsupported transport type. Supported types: stdio, \
             sse, http"
        )));
    }
    if let Some(auth) = cfg.get("auth").filter(|v| !v.is_null()) {
        if auth.as_str() != Some("oauth") {
            return Err(ConfigError::Value(format!(
                "Server '{server_name}' has an unsupported 'auth' value. Only 'oauth' is supported."
            )));
        }
        if server_type == "stdio" {
            return Err(ConfigError::Value(format!(
                "Server '{server_name}' uses stdio transport; 'auth: oauth' is only valid for \
                 http/sse transports."
            )));
        }
        let has_authorization = cfg
            .get("headers")
            .and_then(Value::as_object)
            .is_some_and(|h| h.keys().any(|k| k.to_lowercase() == "authorization"));
        if has_authorization {
            return Err(ConfigError::Value(format!(
                "Server '{server_name}' cannot combine 'auth: oauth' with an 'Authorization' \
                 header."
            )));
        }
    }
    validate_tool_filter_fields(server_name, cfg)
}

fn validate_startup_timeout(server_name: &str, value: &Value) -> Result<(), ConfigError> {
    let Some(seconds) = value.as_f64().filter(|_| value.is_number()) else {
        return Err(ConfigError::Type(format!(
            "Server '{server_name}' 'startupTimeout' must be a number of seconds"
        )));
    };
    if !(seconds.is_finite()
        && (MCP_STARTUP_TIMEOUT_FLOOR..=MCP_STARTUP_TIMEOUT_CEILING).contains(&seconds))
    {
        return Err(ConfigError::Value(format!(
            "Server '{server_name}' 'startupTimeout' must be between {} and {} seconds",
            py_g(MCP_STARTUP_TIMEOUT_FLOOR),
            py_g(MCP_STARTUP_TIMEOUT_CEILING)
        )));
    }
    Ok(())
}

fn validate_tool_filter_fields(
    server_name: &str,
    cfg: &Map<String, Value>,
) -> Result<(), ConfigError> {
    if cfg.contains_key("allowedTools") && cfg.contains_key("disabledTools") {
        return Err(ConfigError::Value(format!(
            "Server '{server_name}' cannot set both 'allowedTools' and 'disabledTools' — pick one."
        )));
    }
    for field in ["allowedTools", "disabledTools"] {
        let Some(value) = cfg.get(field) else { continue };
        let Some(items) = value.as_array().filter(|a| a.iter().all(Value::is_string)) else {
            return Err(ConfigError::Type(format!(
                "Server '{server_name}' '{field}' must be a list of strings"
            )));
        };
        if items.is_empty() {
            return Err(ConfigError::Value(format!(
                "Server '{server_name}' '{field}' must be non-empty; omit the field to disable \
                 filtering."
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

/// Why a config file could not be loaded, Python's exception classes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    /// `FileNotFoundError`.
    NotFound(String),
    /// Another `OSError`.
    Os(String),
    /// `JSONDecodeError`, `UnicodeDecodeError`, `TypeError`, `ValueError`.
    Invalid(String),
}

impl LoadError {
    /// Python's `str(exc)`.
    pub fn message(&self) -> &str {
        match self {
            Self::NotFound(m) | Self::Os(m) | Self::Invalid(m) => m,
        }
    }
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

/// Python's `str(OSError)` for a failed open or read of `path`.
pub fn os_error_message(error: &std::io::Error, path: &str) -> String {
    use std::io::ErrorKind;
    let (errno, text) = match error.kind() {
        ErrorKind::NotFound => (2, "No such file or directory"),
        ErrorKind::PermissionDenied => (13, "Permission denied"),
        ErrorKind::IsADirectory => {
            if cfg!(windows) {
                (13, "Permission denied")
            } else {
                (21, "Is a directory")
            }
        }
        _ => {
            return format!(
                "[Errno {}] {}: {}",
                error.raw_os_error().unwrap_or(5),
                error,
                py_repr(path)
            );
        }
    };
    format!("[Errno {errno}] {text}: {}", py_repr(path))
}

fn looks_like_comment(lines: &[String], lineno: usize) -> bool {
    if lineno < 1 || lineno > lines.len() {
        return false;
    }
    let stripped = lines[lineno - 1].trim_start();
    stripped.starts_with("//") || stripped.starts_with("/*")
}

fn json_error_hint(error: &pyjson::JsonDecodeError, lines: &[String]) -> Option<&'static str> {
    let msg = error.msg.to_lowercase();
    if msg.contains("trailing comma") {
        return Some(
            "Hint: JSON does not allow trailing commas. Remove the comma before the closing '}' \
             or ']'.",
        );
    }
    if looks_like_comment(lines, error.lineno) {
        return Some("Hint: JSON does not allow comments (// or /* */). Remove them.");
    }
    if msg.contains("expecting property name") {
        return Some(
            "Hint: check for trailing commas, a missing key, or an unquoted property name near \
             this position.",
        );
    }
    if msg.contains("expecting value") {
        return Some(
            "Hint: check for a missing value, an extra comma, or unquoted text near this position.",
        );
    }
    if msg.contains("delimiter") {
        return Some(
            "Hint: check for a missing comma, ':', or closing bracket near this position.",
        );
    }
    None
}

fn trailing_comma_pos(doc: &[char], pos: usize) -> Option<usize> {
    if pos >= doc.len() || !matches!(doc[pos], '}' | ']') {
        return None;
    }
    let mut idx = pos;
    while idx > 0 && doc[idx - 1].is_whitespace() {
        idx -= 1;
    }
    (idx > 0 && doc[idx - 1] == ',').then(|| idx - 1)
}

fn json_error_snippet(
    doc: &[char],
    lines: &[String],
    mut lineno: usize,
    mut colno: usize,
    pos: usize,
) -> Option<String> {
    if let Some(trailing) = trailing_comma_pos(doc, pos) {
        lineno = doc[..trailing].iter().filter(|c| **c == '\n').count() + 1;
        let line_start = doc[..trailing].iter().rposition(|c| *c == '\n').map_or(0, |i| i + 1);
        colno = trailing - line_start + 1;
    }
    if lineno < 1 || lineno > lines.len() {
        return None;
    }
    let source = lines[lineno - 1].trim_end();
    if source.is_empty() {
        return None;
    }
    let caret = colno.saturating_sub(1).min(source.chars().count());
    Some(format!("    {source}\n    {}^", " ".repeat(caret)))
}

/// Python's `_load_mcp_config_json`.
///
/// # Errors
///
/// A missing file, an unreadable one, or text that is not JSON.
pub fn load_mcp_config_json(config_path: &str) -> Result<Value, LoadError> {
    load_mcp_config_json_in(config_path, Path::new(""))
}

/// [`load_mcp_config_json`] with a relative `config_path` taken from `base`;
/// messages name `config_path` as given.
///
/// # Errors
///
/// See [`load_mcp_config_json`].
pub fn load_mcp_config_json_in(config_path: &str, base: &Path) -> Result<Value, LoadError> {
    let path = &base.join(config_path);
    if !path.exists() {
        return Err(LoadError::NotFound(format!("MCP config file not found: {config_path}")));
    }
    let bytes =
        std::fs::read(path).map_err(|e| LoadError::Os(os_error_message(&e, config_path)))?;
    let text = match std::str::from_utf8(&bytes) {
        Ok(text) => text,
        Err(e) => return Err(LoadError::Invalid(pyjson::utf8_error(&bytes, &e))),
    };
    // Text mode: universal newlines.
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    pyjson::loads(&text).map_err(|error| {
        let doc = pyjson::chars(&text);
        let lines = pyjson::splitlines(&doc);
        let mut parts = vec![format!("Invalid JSON in MCP config file: {}", error.msg)];
        if let Some(hint) = json_error_hint(&error, &lines) {
            parts.push(hint.to_owned());
        }
        if let Some(snippet) =
            json_error_snippet(&doc, &lines, error.lineno, error.colno, error.pos)
        {
            parts.push(snippet);
        }
        LoadError::Invalid(
            pyjson::JsonDecodeError::new(parts.join("\n"), &doc, error.pos).to_string(),
        )
    })
}

/// Python's `_validate_mcp_config_top_level`.
///
/// # Errors
///
/// Python's messages for a config without a usable `mcpServers` table.
pub fn validate_mcp_config_top_level(config: &Value) -> Result<(), ConfigError> {
    let missing = || {
        ConfigError::Value(
            "MCP config must contain 'mcpServers' field. Expected format: {\"mcpServers\": \
             {\"server-name\": {...}}}"
                .into(),
        )
    };
    let servers = match config {
        Value::Object(map) => map.get("mcpServers").ok_or_else(missing)?,
        Value::String(text) if text.contains("mcpServers") => {
            return Err(ConfigError::Type("string indices must be integers, not 'str'".into()));
        }
        Value::Array(items) if items.iter().any(|i| i.as_str() == Some("mcpServers")) => {
            return Err(ConfigError::Type(
                "list indices must be integers or slices, not str".into(),
            ));
        }
        Value::String(_) | Value::Array(_) => return Err(missing()),
        other => {
            return Err(ConfigError::Type(format!(
                "argument of type '{}' is not a container or iterable",
                py_type_name(other)
            )));
        }
    };
    let Value::Object(servers) = servers else {
        return Err(ConfigError::Type("'mcpServers' field must be a dictionary".into()));
    };
    if servers.is_empty() {
        return Err(ConfigError::Value(
            "'mcpServers' field is empty - no servers configured".into(),
        ));
    }
    Ok(())
}

/// The `mcpServers` table of a loaded config (empty when absent).
pub fn servers_of(config: &Value) -> Map<String, Value> {
    config.get("mcpServers").and_then(Value::as_object).cloned().unwrap_or_default()
}

/// Python's `_validate_mcp_config_servers`.
///
/// # Errors
///
/// The first invalid server's message.
pub fn validate_mcp_config_servers(config: &Value) -> Result<(), ConfigError> {
    for (name, server) in servers_of(config) {
        validate_server_config(&name, &server)?;
    }
    Ok(())
}

/// Python's `_drop_invalid_mcp_config_servers`: the valid servers and the
/// errors of the others.
pub fn drop_invalid_mcp_config_servers(
    servers: &Map<String, Value>,
) -> (Map<String, Value>, Vec<(String, String)>) {
    let mut valid = Map::new();
    let mut errors = Vec::new();
    for (name, server) in servers {
        match validate_server_config(name, server) {
            Ok(()) => {
                valid.insert(name.clone(), server.clone());
            }
            Err(e) => errors.push((name.clone(), e.message().to_owned())),
        }
    }
    (valid, errors)
}

/// Python's `_load_mcp_config_top_level`.
///
/// # Errors
///
/// See [`load_mcp_config_json`] and [`validate_mcp_config_top_level`].
pub fn load_mcp_config_top_level(path: &Path) -> Result<Value, LoadError> {
    let config = load_mcp_config_json(&path.display().to_string())?;
    validate_mcp_config_top_level(&config)
        .map_err(|e| LoadError::Invalid(e.message().to_owned()))?;
    Ok(config)
}

/// Python's `load_mcp_config`.
///
/// # Errors
///
/// See [`load_mcp_config_top_level`]; also the first invalid server.
pub fn load_mcp_config(config_path: &str) -> Result<Value, LoadError> {
    load_mcp_config_in(config_path, Path::new(""))
}

/// [`load_mcp_config`] with a relative `config_path` taken from `base`.
///
/// # Errors
///
/// See [`load_mcp_config`].
pub fn load_mcp_config_in(config_path: &str, base: &Path) -> Result<Value, LoadError> {
    let config = load_mcp_config_json_in(config_path, base)?;
    validate_mcp_config_top_level(&config)
        .map_err(|e| LoadError::Invalid(e.message().to_owned()))?;
    validate_mcp_config_servers(&config).map_err(|e| LoadError::Invalid(e.message().to_owned()))?;
    Ok(config)
}

/// Python's `load_mcp_config_with_error`: `(config, error)`; a missing file
/// is neither.
pub fn load_mcp_config_with_error(path: &Path) -> (Option<Value>, Option<String>) {
    match load_mcp_config(&path.display().to_string()) {
        Ok(config) => (Some(config), None),
        Err(LoadError::NotFound(_)) => (None, None),
        Err(LoadError::Os(m)) => {
            tracing::warn!("Skipping unreadable MCP config {}: {m}", path.display());
            (None, Some(format!("Unreadable: {m}")))
        }
        Err(LoadError::Invalid(m)) => {
            tracing::warn!("Skipping invalid MCP config {}: {m}", path.display());
            (None, Some(m))
        }
    }
}

/// Python's `_load_mcp_config_top_level_with_error`.
pub fn load_mcp_config_top_level_with_error(path: &Path) -> (Option<Value>, Option<String>) {
    match load_mcp_config_top_level(path) {
        Ok(config) => (Some(config), None),
        Err(LoadError::NotFound(_)) => (None, None),
        Err(LoadError::Os(m)) => {
            tracing::warn!("Skipping unreadable MCP config {}: {m}", path.display());
            (None, Some(format!("Unreadable: {m}")))
        }
        Err(LoadError::Invalid(m)) => {
            tracing::warn!("Skipping invalid MCP config {}: {m}", path.display());
            (None, Some(m))
        }
    }
}

// ---------------------------------------------------------------------------
// Discovery
// ---------------------------------------------------------------------------

/// Display strings of the discovered paths, Python's
/// `MCP_CONFIG_DISCOVERY_PATHS` (the two project rows; the user row is
/// `Paths::display` of [`user_mcp_config_file`]).
pub const PROJECT_DISCOVERY_ROWS: [(&str, &str); 2] = [
    ("<project-root>/.deepagents/.mcp.json", "project subdir"),
    ("<project-root>/.mcp.json", "project root"),
];

/// `~/.deepagents/.mcp.json`, Python's `PATHS.profile.mcp_config_file`.
pub fn user_mcp_config_file(paths: &Paths) -> PathBuf {
    paths.root.join(".mcp.json")
}

/// Python's `_resolve_project_config_base(None)`: the project root (closest
/// `.git`), else the working directory.
pub fn project_config_base(cwd: &Path) -> PathBuf {
    crate::paths::find_project_root(cwd).unwrap_or_else(|| cwd.to_path_buf())
}

/// Trust provenance of a discovered config, Python's `MCPConfigScope`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// The user's own `.mcp.json`.
    User,
    /// A repository-controlled `.mcp.json`.
    Project,
}

/// Python's `DiscoveredMCPConfig`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredConfig {
    /// The file.
    pub path: PathBuf,
    /// Its trust scope.
    pub scope: Scope,
    /// The project root approvals are checked against (project scope only).
    pub project_root: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Identity {
    Same,
    Different,
    Unknown,
}

fn same_config_location(first: &Path, second: &Path) -> Identity {
    if first == second {
        return Identity::Same;
    }
    match (std::fs::canonicalize(first), std::fs::canonicalize(second)) {
        (Ok(a), Ok(b)) => {
            if a == b {
                Identity::Same
            } else {
                Identity::Different
            }
        }
        _ => {
            tracing::warn!(
                "Could not determine whether {} and {} are the same MCP config; the pair cannot \
                 be told apart",
                first.display(),
                second.display()
            );
            Identity::Unknown
        }
    }
}

fn append_discovered(found: &mut Vec<DiscoveredConfig>, candidate: DiscoveredConfig) {
    if candidate.scope != Scope::Project {
        found.push(candidate);
        return;
    }
    for index in 0..found.len() {
        let identity = same_config_location(&found[index].path, &candidate.path);
        if identity == Identity::Different {
            continue;
        }
        if identity == Identity::Unknown && found[index].scope == candidate.scope {
            continue;
        }
        if identity == Identity::Same {
            if found[index].scope != candidate.scope {
                tracing::warn!(
                    "MCP config {} is both the user profile config and a project config, so it \
                     now loads at project scope. Its servers require project trust approval. \
                     Set DEEPAGENTS_HOME to a directory outside {} to keep them user-trusted.",
                    found[index].path.display(),
                    candidate.project_root.as_deref().unwrap_or(Path::new("")).display()
                );
            }
            found.remove(index);
            found.push(candidate);
            return;
        }
        tracing::warn!(
            "Demoting MCP config {} to project scope because it could not be distinguished from {}",
            found[index].path.display(),
            candidate.path.display()
        );
        found[index] = DiscoveredConfig {
            path: found[index].path.clone(),
            scope: Scope::Project,
            project_root: candidate.project_root.clone(),
        };
        found.push(candidate);
        return;
    }
    found.push(candidate);
}

/// Python's `discover_mcp_config_sources`: the existing configs in
/// precedence order (user, `<root>/.deepagents/.mcp.json`,
/// `<root>/.mcp.json`).
pub fn discover_mcp_config_sources(paths: &Paths, project_root: &Path) -> Vec<DiscoveredConfig> {
    let candidates = [
        DiscoveredConfig {
            path: user_mcp_config_file(paths),
            scope: Scope::User,
            project_root: None,
        },
        DiscoveredConfig {
            path: project_root.join(".deepagents").join(".mcp.json"),
            scope: Scope::Project,
            project_root: Some(project_root.to_path_buf()),
        },
        DiscoveredConfig {
            path: project_root.join(".mcp.json"),
            scope: Scope::Project,
            project_root: Some(project_root.to_path_buf()),
        },
    ];
    let mut found = Vec::new();
    for candidate in candidates {
        if candidate.path.is_file() {
            append_discovered(&mut found, candidate);
        }
    }
    found
}

/// Python's `MCPConfigSources`.
#[derive(Debug, Clone, Default)]
pub struct ConfigSources {
    /// User-scoped paths.
    pub user_paths: Vec<PathBuf>,
    /// Project-scoped paths.
    pub project_paths: Vec<PathBuf>,
    /// Trust root of each project path.
    pub project_roots: HashMap<PathBuf, PathBuf>,
}

impl ConfigSources {
    /// Python's `MCPConfigSources.from_sources`.
    pub fn from_sources(found: &[DiscoveredConfig]) -> Self {
        let mut sources = Self::default();
        for source in found {
            match source.scope {
                Scope::User => sources.user_paths.push(source.path.clone()),
                Scope::Project => {
                    sources.project_paths.push(source.path.clone());
                    if let Some(root) = &source.project_root {
                        sources.project_roots.insert(source.path.clone(), root.clone());
                    }
                }
            }
        }
        sources
    }
}

/// Python's `ProjectServerSummary`: `(name, kind, summary)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectServerSummary {
    /// Server name.
    pub name: String,
    /// Transport kind.
    pub kind: String,
    /// The command line or URL.
    pub summary: String,
}

/// Python's `extract_project_server_summaries`.
pub fn extract_project_server_summaries(servers: &Map<String, Value>) -> Vec<ProjectServerSummary> {
    let mut out = Vec::new();
    for (name, server) in servers {
        let Value::Object(server) = server else { continue };
        let kind = resolve_server_type(server);
        let summary = if kind == "stdio" {
            let args = server
                .get("args")
                .filter(|v| py_truthy(v))
                .and_then(Value::as_array)
                .map(|a| a.iter().map(py_str).collect::<Vec<_>>().join(" "))
                .unwrap_or_default();
            let command = server.get("command").map(py_str).unwrap_or_default();
            format!("{command} {args}").trim().to_owned()
        } else if SUPPORTED_REMOTE_TYPES.contains(&kind.as_str()) {
            server.get("url").map(py_str).unwrap_or_default()
        } else {
            String::new()
        };
        out.push(ProjectServerSummary { name: name.clone(), kind, summary });
    }
    out
}

/// Python's `merge_mcp_configs`: later definitions win.
pub fn merge_mcp_configs(configs: &[Value]) -> Map<String, Value> {
    let mut merged = Map::new();
    for config in configs {
        if let Some(servers) = config.get("mcpServers").and_then(Value::as_object) {
            for (name, server) in servers {
                merged.insert(name.clone(), server.clone());
            }
        }
    }
    merged
}

/// Python's `_merge_mcp_configs_with_sources`.
pub fn merge_mcp_configs_with_sources(
    configs: &[(PathBuf, Value)],
) -> (Map<String, Value>, HashMap<String, PathBuf>) {
    let mut servers = Map::new();
    let mut sources = HashMap::new();
    for (path, config) in configs {
        if let Some(found) = config.get("mcpServers").and_then(Value::as_object) {
            for (name, server) in found {
                servers.insert(name.clone(), server.clone());
                sources.insert(name.clone(), path.clone());
            }
        }
    }
    (servers, sources)
}

/// Python's `resolve_mcp_server_sources`.
pub fn resolve_mcp_server_sources(config_paths: &[PathBuf]) -> HashMap<String, PathBuf> {
    let loaded: Vec<(PathBuf, Value)> = config_paths
        .iter()
        .filter_map(|p| load_mcp_config_top_level_with_error(p).0.map(|c| (p.clone(), c)))
        .collect();
    merge_mcp_configs_with_sources(&loaded).1
}

/// Python's `is_user_mcp_config_path`.
pub fn is_user_mcp_config_path(paths: &Paths, path: &Path) -> bool {
    same_config_location(path, &user_mcp_config_file(paths)) == Identity::Same
}

/// Python's `load_merged_mcp_configs_lenient`.
pub fn load_merged_mcp_configs_lenient(
    config_paths: &[PathBuf],
    disabled: &std::collections::BTreeSet<String>,
) -> Option<Map<String, Value>> {
    let configs: Vec<Value> =
        config_paths.iter().filter_map(|p| load_mcp_config_top_level_with_error(p).0).collect();
    if configs.is_empty() {
        return None;
    }
    let merged = merge_mcp_configs(&configs);
    let filtered: Map<String, Value> =
        merged.into_iter().filter(|(name, _)| !disabled.contains(name)).collect();
    let (valid, errors) = drop_invalid_mcp_config_servers(&filtered);
    for (name, error) in &errors {
        tracing::warn!("Skipping invalid merged MCP server {}: {error}", py_repr(name));
    }
    if !errors.is_empty() && valid.is_empty() {
        return None;
    }
    Some(valid)
}

/// Python's `_config_uses_env_interpolation`.
pub fn config_uses_env_interpolation(server: &Map<String, Value>) -> bool {
    let mut values: Vec<&Value> = Vec::new();
    values.extend(server.get("command"));
    values.extend(server.get("url"));
    if let Some(Value::Array(args)) = server.get("args") {
        values.extend(args.iter());
    }
    for key in ["env", "headers"] {
        if let Some(Value::Object(map)) = server.get(key) {
            values.extend(map.values());
        }
    }
    values.iter().any(|v| v.as_str().is_some_and(|s| s.contains("${")))
}

/// Python's `shutil.which(command)` against the snapshot's `PATH`.
pub fn which(command: &str, env: &Env) -> Option<PathBuf> {
    let candidate = Path::new(command);
    let exts: Vec<String> = if cfg!(windows) {
        env.get("PATHEXT")
            .unwrap_or(".COM;.EXE;.BAT;.CMD;.VBS;.JS;.WS;.MSC")
            .split(';')
            .filter(|e| !e.is_empty())
            .map(str::to_lowercase)
            .collect()
    } else {
        Vec::new()
    };
    let is_exec = |path: &Path| -> bool {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            path.is_file() && path.metadata().is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
        }
        #[cfg(not(unix))]
        {
            path.is_file()
        }
    };
    let with_exts = |base: &Path| -> Option<PathBuf> {
        if cfg!(windows) {
            let lower = base.to_string_lossy().to_lowercase();
            if exts.iter().any(|e| lower.ends_with(e.as_str())) && is_exec(base) {
                return Some(base.to_path_buf());
            }
            for ext in &exts {
                let mut name = base.as_os_str().to_owned();
                name.push(ext);
                let path = PathBuf::from(name);
                if is_exec(&path) {
                    return Some(path);
                }
            }
            None
        } else {
            is_exec(base).then(|| base.to_path_buf())
        }
    };
    if candidate.components().count() > 1 || candidate.is_absolute() {
        return with_exts(candidate);
    }
    let path_var = env.get("PATH")?;
    let separator = if cfg!(windows) { ';' } else { ':' };
    path_var
        .split(separator)
        .filter(|d| !d.is_empty())
        .find_map(|dir| with_exts(&Path::new(dir).join(command)))
}

/// Python's `_check_stdio_server`.
///
/// # Errors
///
/// Python's `RuntimeError` messages.
pub fn check_stdio_server(
    server_name: &str,
    server: &Map<String, Value>,
    env: &Env,
) -> Result<(), String> {
    let Some(command) = server.get("command").filter(|c| !c.is_null()) else {
        return Err(format!("MCP server '{server_name}': missing 'command' in config."));
    };
    let command = py_str(command);
    if which(&command, env).is_none() {
        return Err(format!(
            "MCP server '{server_name}': configured command not found on PATH. Install it or \
             check your MCP config."
        ));
    }
    Ok(())
}

/// A ranged seconds option: the environment variable, then `[mcp].<key>`
/// of `config.toml`, then the default; out-of-range values fall through.
pub fn resolve_seconds_option(
    env: &Env,
    document: &Value,
    env_var: &str,
    key: &str,
    default: f64,
    range: (f64, f64),
) -> f64 {
    let valid = |v: f64| v.is_finite() && range.0 <= v && v <= range.1;
    if let Some(raw) = env.get(env_var).map(str::trim).filter(|r| !r.is_empty()) {
        match raw.parse::<f64>() {
            Ok(v) if valid(v) => return v,
            _ => tracing::warn!(
                "Ignoring env mcp.{key} {} (expected seconds in [{}, {}]); falling through to \
                 the next config source",
                py_repr(raw),
                py_g(range.0),
                py_g(range.1)
            ),
        }
    }
    if let Some(value) = document.get("mcp").and_then(|m| m.get(key)) {
        match value.as_f64().filter(|_| !value.is_boolean()) {
            Some(v) if valid(v) => return v,
            _ => tracing::warn!(
                "Ignoring config.toml mcp.{key} {} (expected seconds in [{}, {}]); falling \
                 through to the next config source",
                py_repr_value(value),
                py_g(range.0),
                py_g(range.1)
            ),
        }
    }
    default
}

/// Python's `resolve_mcp_startup_timeout_with_source()[0]`.
pub fn resolve_mcp_startup_timeout(env: &Env, document: &Value) -> f64 {
    resolve_seconds_option(
        env,
        document,
        MCP_STARTUP_TIMEOUT_ENV,
        "startup_timeout",
        MCP_STARTUP_TIMEOUT_SECONDS_DEFAULT,
        (MCP_STARTUP_TIMEOUT_FLOOR, MCP_STARTUP_TIMEOUT_CEILING),
    )
}

/// Python's `resolve_mcp_tool_timeout`.
pub fn resolve_mcp_tool_timeout(env: &Env, document: &Value) -> f64 {
    resolve_seconds_option(
        env,
        document,
        MCP_TOOL_TIMEOUT_ENV,
        "tool_timeout",
        MCP_TOOL_TIMEOUT_SECONDS_DEFAULT,
        (MCP_TOOL_TIMEOUT_FLOOR, MCP_TOOL_TIMEOUT_CEILING),
    )
}
