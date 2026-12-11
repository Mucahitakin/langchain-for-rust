//! Validated Hooks v2 configuration: loading, merging, hashing and the
//! legacy migration, Python's `deepagents_code.hooks.loading`,
//! `hooks.models.config` and `hooks.migration`.
//!
//! Precedence (highest first, earlier in reduction order): the project's
//! `.deepagents/hooks.json` (trusted workspaces only), the user's
//! `~/.deepagents/hooks.json`, then plugin documents.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::models::{HookDiagnostic, HookEvent};

/// Python's `_LEGACY_HOOKS_REMOVAL_DATE`.
pub const LEGACY_HOOKS_REMOVAL_DATE: &str = "September 1, 2026";
/// Python's `HOOK_SUBPROCESS_TIMEOUT`: the legacy command timeout.
pub const HOOK_SUBPROCESS_TIMEOUT: f64 = 5.0;

/// Every event in Python's `HookEvent` declaration order.
pub const ALL_EVENTS: [HookEvent; 12] = [
    HookEvent::SessionStart,
    HookEvent::UserPromptSubmit,
    HookEvent::SessionEnd,
    HookEvent::PermissionRequest,
    HookEvent::Notification,
    HookEvent::PreToolUse,
    HookEvent::PostToolUse,
    HookEvent::PostToolUseFailure,
    HookEvent::PreCompact,
    HookEvent::Stop,
    HookEvent::SubagentStart,
    HookEvent::SubagentStop,
];

/// A legacy command run by the migration adapter: Python runs it through
/// `python -m deepagents_code.hooks.migration EVENT ARGV`; this port runs
/// the same adapter in process.
#[derive(Debug, Clone, PartialEq)]
pub struct LegacyAdapter {
    /// The legacy dotted event name, such as `session.end`.
    pub event: String,
    /// The legacy command.
    pub argv: Vec<String>,
}

/// One command handler, Python's `CommandHandlerSpec`.
#[derive(Debug, Clone, PartialEq)]
pub struct HandlerSpec {
    /// The shell command.
    pub command: String,
    /// Direct argv (the legacy-migration field).
    pub argv: Option<Vec<String>>,
    /// Timeout in seconds.
    pub timeout: Option<f64>,
    /// `statusMessage`.
    pub status_message: Option<String>,
    /// `onError`: `continue` (default) or `deny`.
    pub on_error_deny: bool,
    /// The in-process legacy adapter, for migrated legacy entries.
    pub legacy: Option<LegacyAdapter>,
}

impl HandlerSpec {
    /// A plain shell handler.
    pub fn command(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            argv: None,
            timeout: None,
            status_message: None,
            on_error_deny: false,
            legacy: None,
        }
    }

    fn canonical(&self) -> Value {
        let mut object = Map::new();
        object.insert("type".into(), json!("command"));
        object.insert("command".into(), json!(self.command));
        if let Some(argv) = &self.argv {
            object.insert("argv".into(), json!(argv));
        }
        if let Some(timeout) = self.timeout {
            object.insert("timeout".into(), json!(timeout));
        }
        if let Some(message) = &self.status_message {
            object.insert("statusMessage".into(), json!(message));
        }
        if self.on_error_deny {
            object.insert("onError".into(), json!("deny"));
        }
        Value::Object(object)
    }
}

/// A matcher and its handlers, Python's `MatcherGroup`.
#[derive(Debug, Clone, PartialEq)]
pub struct MatcherGroup {
    /// The matcher.
    pub matcher: Option<String>,
    /// The handlers in order.
    pub hooks: Vec<HandlerSpec>,
}

/// Where a group came from, Python's `HooksSource`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HooksSource {
    /// A project or user file (or none, Python's `UNSOURCED`).
    File {
        /// The resolved path.
        location: String,
    },
    /// A plugin document.
    Plugin {
        /// The document location.
        location: String,
        /// The plugin id.
        plugin_id: String,
        /// Variables the plugin defines, also set in the handler environment.
        env: Vec<(String, String)>,
    },
}

impl HooksSource {
    /// Python's `resolve_variables`.
    pub fn resolve_variables(&self, value: &str, shell_syntax: bool) -> String {
        match self {
            Self::File { .. } => value.to_owned(),
            Self::Plugin { env, .. } => {
                if shell_syntax && !cfg!(windows) {
                    return value.to_owned();
                }
                let mut value = value.to_owned();
                for (key, replacement) in env {
                    let with = if shell_syntax { format!("%{key}%") } else { replacement.clone() };
                    value = value.replace(&format!("${{{key}}}"), &with);
                }
                value
            }
        }
    }

    /// The plugin environment overlay.
    pub fn env(&self) -> &[(String, String)] {
        match self {
            Self::File { .. } => &[],
            Self::Plugin { env, .. } => env,
        }
    }
}

/// A group with its source.
pub type SourcedGroup = (HooksSource, MatcherGroup);

/// The merged configuration, Python's `LoadedHooksConfig`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedHooksConfig {
    /// Groups per event, in `HookEvent` merge order.
    pub groups: Vec<(HookEvent, Vec<SourcedGroup>)>,
    /// Load diagnostics.
    pub diagnostics: Vec<HookDiagnostic>,
    /// The files that contributed.
    pub sources: Vec<PathBuf>,
    /// Python's `snapshot_id`.
    pub snapshot_id: String,
    /// Whether the project file was loaded.
    pub project_source_loaded: bool,
    /// SHA-256 of the project file bytes that were loaded.
    pub project_source_fingerprint: Option<String>,
}

/// `{project_root}/.deepagents/hooks.json`.
pub fn project_hooks_path(project_root: &Path) -> PathBuf {
    project_root.join(".deepagents").join("hooks.json")
}

/// `{profile}/hooks.json`.
pub fn user_hooks_path(profile_root: &Path) -> PathBuf {
    profile_root.join("hooks.json")
}

/// Python's `Path.resolve(strict=False)`: canonical where it exists.
pub fn resolve_path(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
    };
    if let Ok(canonical) = dunce_canonical(&absolute) {
        return canonical;
    }
    // Resolve the longest existing ancestor and append the rest.
    let mut tail = Vec::new();
    let mut current = absolute.clone();
    while let Some(parent) = current.parent().map(Path::to_path_buf) {
        if let Some(name) = current.file_name() {
            tail.push(name.to_owned());
        }
        if let Ok(base) = dunce_canonical(&parent) {
            let mut out = base;
            for part in tail.iter().rev() {
                out.push(part);
            }
            return out;
        }
        current = parent;
    }
    crate::paths::normalize(&absolute)
}

fn dunce_canonical(path: &Path) -> std::io::Result<PathBuf> {
    let canonical = std::fs::canonicalize(path)?;
    // Strip the `\\?\` prefix Windows adds, as Python's `resolve` does.
    let text = canonical.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\")
        && !rest.starts_with("UNC\\")
    {
        return Ok(PathBuf::from(rest));
    }
    Ok(canonical)
}

/// Loads, validates, merges and hashes the configuration, Python's
/// `load_hooks_config`. `documents` are decoded plugin documents with
/// their sources, merged last.
pub fn load_hooks_config(
    project_root: &Path,
    workspace_trusted: bool,
    profile_root: &Path,
    documents: &[(HooksSource, Value)],
    document_diagnostics: &[HookDiagnostic],
) -> LoadedHooksConfig {
    let mut diagnostics: Vec<HookDiagnostic> = document_diagnostics.to_vec();
    let mut merged: Vec<(HookEvent, Vec<SourcedGroup>)> = Vec::new();
    let mut sources = Vec::new();
    let mut project_loaded = false;
    let mut project_fingerprint = None;

    let mut merge = |groups: Vec<(HookEvent, Vec<MatcherGroup>)>, source: &HooksSource| {
        for (event, event_groups) in groups {
            let index = match merged.iter().position(|(e, _)| *e == event) {
                Some(i) => i,
                None => {
                    merged.push((event, Vec::new()));
                    merged.len() - 1
                }
            };
            merged[index].1.extend(event_groups.into_iter().map(|g| (source.clone(), g)));
        }
    };

    let mut ingest =
        |path: &Path, as_project: bool, merge: &mut dyn FnMut(Document, &HooksSource)| {
            let resolved = resolve_path(path);
            let (document, file_diagnostics, fingerprint) = read_hooks_document(&resolved);
            diagnostics.extend(file_diagnostics);
            let Some(document) = document else { return };
            if as_project {
                project_loaded = true;
                project_fingerprint = fingerprint;
            }
            sources.push(resolved.clone());
            merge(document, &HooksSource::File { location: resolved.display().to_string() });
        };

    if workspace_trusted {
        let project_path = resolve_path(&project_hooks_path(project_root));
        let user_path = resolve_path(&user_hooks_path(profile_root));
        ingest(&project_path, true, &mut merge);
        if user_path != project_path {
            ingest(&user_path, false, &mut merge);
        }
    } else {
        ingest(&user_hooks_path(profile_root), false, &mut merge);
    }
    for (source, raw) in documents {
        let location = match source {
            HooksSource::File { location } | HooksSource::Plugin { location, .. } => location,
        };
        let (document, validation) = validate_hooks_document(raw, Path::new(location));
        diagnostics.extend(validation);
        if let Some(document) = document {
            merge(document, source);
        }
    }
    let snapshot_id = compute_snapshot_id(&merged);
    LoadedHooksConfig {
        groups: merged,
        diagnostics,
        sources,
        snapshot_id,
        project_source_loaded: project_loaded,
        project_source_fingerprint: project_fingerprint,
    }
}

fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            Value::Object(keys.into_iter().map(|k| (k.clone(), sort_keys(&map[k]))).collect())
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        other => other.clone(),
    }
}

/// Python's `canonical_hooks_bytes`: compact sorted JSON.
pub fn canonical_hooks_bytes(groups: &[(HookEvent, Vec<SourcedGroup>)]) -> Vec<u8> {
    let mut hooks = Map::new();
    for event in ALL_EVENTS {
        let Some((_, event_groups)) = groups.iter().find(|(e, _)| *e == event) else { continue };
        let items: Vec<Value> = event_groups
            .iter()
            .map(|(source, group)| {
                let mut object = Map::new();
                object.insert(
                    "hooks".into(),
                    Value::Array(group.hooks.iter().map(HandlerSpec::canonical).collect()),
                );
                if let Some(matcher) = &group.matcher {
                    object.insert("matcher".into(), json!(matcher));
                }
                if let HooksSource::Plugin { plugin_id, env, .. } = source {
                    object.insert("origin".into(), json!(plugin_id));
                    if !env.is_empty() {
                        let mut sorted = env.clone();
                        sorted.sort();
                        object.insert(
                            "env".into(),
                            Value::Object(sorted.into_iter().map(|(k, v)| (k, json!(v))).collect()),
                        );
                    }
                }
                Value::Object(object)
            })
            .collect();
        hooks.insert(event.as_str().into(), Value::Array(items));
    }
    let payload = sort_keys(&json!({ "hooks": hooks }));
    serde_json::to_vec(&payload).unwrap_or_default()
}

/// Python's `compute_snapshot_id`.
pub fn compute_snapshot_id(groups: &[(HookEvent, Vec<SourcedGroup>)]) -> String {
    hex(&Sha256::digest(canonical_hooks_bytes(groups)))
}

/// Lowercase hex.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Decodes one document and fingerprints its bytes, Python's
/// `read_hooks_json`: `(decoded, document, diagnostics, fingerprint)`.
pub fn read_hooks_json(path: &Path) -> (bool, Value, Vec<HookDiagnostic>, Option<String>) {
    if !path.is_file() {
        return (false, Value::Null, Vec::new(), None);
    }
    let failure = |detail: String| {
        let message = format!("Failed to read hooks config at {}: {detail}", path.display());
        tracing::warn!("{message}");
        let diagnostic = HookDiagnostic::warning("config_read_failed", message)
            .field(&path.display().to_string());
        (false, Value::Null, vec![diagnostic], None)
    };
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => return failure(e.to_string()),
    };
    let text = match std::str::from_utf8(&bytes) {
        Ok(t) => t,
        Err(e) => return failure(format!("'utf-8' codec can't decode bytes: {e}")),
    };
    match serde_json::from_str::<Value>(text) {
        Ok(value) => (true, value, Vec::new(), Some(hex(&Sha256::digest(&bytes)))),
        Err(e) => failure(e.to_string()),
    }
}

type Document = Vec<(HookEvent, Vec<MatcherGroup>)>;

fn read_hooks_document(path: &Path) -> (Option<Document>, Vec<HookDiagnostic>, Option<String>) {
    let (decoded, data, diagnostics, fingerprint) = read_hooks_json(path);
    if !decoded {
        return (None, diagnostics, None);
    }
    let (document, diagnostics) = parse_hooks_document(&data, path);
    (document, diagnostics, fingerprint)
}

/// Whether `data` is the legacy list-shaped document.
pub fn is_legacy_hooks_document(data: &Value) -> bool {
    matches!(data.get("hooks"), Some(Value::Array(items)) if items.iter().all(Value::is_object))
        && data.is_object()
}

/// Validates a decoded file document, migrating the legacy shape, Python's
/// `parse_hooks_document`.
pub fn parse_hooks_document(data: &Value, path: &Path) -> (Option<Document>, Vec<HookDiagnostic>) {
    if is_legacy_hooks_document(data) {
        let entries: Vec<&Map<String, Value>> = data
            .get("hooks")
            .and_then(Value::as_array)
            .map(|items| items.iter().filter_map(Value::as_object).collect())
            .unwrap_or_default();
        let migrated = migrate_legacy_hooks(&entries);
        let shown = path.display();
        let migrated_any = migrated.iter().any(|(_, groups)| !groups.is_empty());
        let message = if migrated_any {
            format!(
                "Migrated semantically equivalent legacy hooks from {shown}; unsupported legacy \
                 events remain unmapped"
            )
        } else {
            format!(
                "Legacy hooks at {shown} contained no events that are safe to migrate to Hooks v2"
            )
        };
        let field = shown.to_string();
        let diagnostics = vec![
            HookDiagnostic::warning(
                "legacy_deprecated",
                format!(
                    "Legacy hooks configuration at {shown} is deprecated and will stop being \
                     supported on {LEGACY_HOOKS_REMOVAL_DATE}"
                ),
            )
            .field(&field),
            HookDiagnostic::warning(
                if migrated_any { "legacy_migrated" } else { "legacy_unmapped" },
                message,
            )
            .field(&field),
        ];
        return (Some(migrated), diagnostics);
    }
    validate_hooks_document(data, path)
}

fn invalid_config(path: &Path, field: &str, detail: &str) -> HookDiagnostic {
    let location = if field.is_empty() {
        path.display().to_string()
    } else {
        format!("{}:{field}", path.display())
    };
    let message = format!("Invalid hooks config at {location}: {detail}");
    tracing::warn!("{message}");
    HookDiagnostic::warning("invalid_config", message).field(&location)
}

fn validate_hooks_document(data: &Value, path: &Path) -> (Option<Document>, Vec<HookDiagnostic>) {
    let Some(object) = data.as_object() else {
        return (None, vec![invalid_config(path, "", "expected an object")]);
    };
    let Some(raw_hooks) = object.get("hooks").and_then(Value::as_object) else {
        return (None, vec![invalid_config(path, "hooks", "expected an object")]);
    };
    let mut hooks: Document = Vec::new();
    let mut diagnostics = Vec::new();
    for (raw_event, raw_groups) in raw_hooks {
        let event_field = format!("hooks.{raw_event}");
        let Some(event) = HookEvent::parse(raw_event) else {
            diagnostics.push(invalid_config(path, &event_field, "unknown hook event"));
            continue;
        };
        let Some(raw_groups) = raw_groups.as_array() else {
            diagnostics.push(invalid_config(
                path,
                &event_field,
                "expected a list of matcher groups",
            ));
            continue;
        };
        let mut groups = Vec::new();
        for (index, raw_group) in raw_groups.iter().enumerate() {
            let field = format!("{event_field}[{index}]");
            let (group, group_diagnostics) = validate_matcher_group(raw_group, path, &field);
            diagnostics.extend(group_diagnostics);
            groups.extend(group);
        }
        if !groups.is_empty() || raw_groups.is_empty() {
            // A duplicate key in JSON keeps the last value, as `json.loads`.
            hooks.retain(|(e, _)| *e != event);
            hooks.push((event, groups));
        }
    }
    if !raw_hooks.is_empty() && hooks.is_empty() {
        return (None, diagnostics);
    }
    (Some(hooks), diagnostics)
}

fn validate_matcher_group(
    data: &Value,
    path: &Path,
    field: &str,
) -> (Option<MatcherGroup>, Vec<HookDiagnostic>) {
    let Some(object) = data.as_object() else {
        return (None, vec![invalid_config(path, field, "expected an object")]);
    };
    let Some(raw_handlers) = object.get("hooks").and_then(Value::as_array) else {
        return (
            None,
            vec![invalid_config(path, &format!("{field}.hooks"), "expected a list of handlers")],
        );
    };
    let mut handlers = Vec::new();
    let mut diagnostics = Vec::new();
    for (index, raw) in raw_handlers.iter().enumerate() {
        match validate_handler(raw) {
            Ok(spec) => handlers.push(spec),
            Err(errors) => {
                diagnostics.push(invalid_config(
                    path,
                    &format!("{field}.hooks[{index}]"),
                    &errors.join("; "),
                ));
            }
        }
    }
    if !raw_handlers.is_empty() && handlers.is_empty() {
        return (None, diagnostics);
    }
    let matcher = match object.get("matcher") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(_) => {
            diagnostics.push(invalid_config(path, field, "Input should be a valid string"));
            return (None, diagnostics);
        }
    };
    (Some(MatcherGroup { matcher, hooks: handlers }), diagnostics)
}

/// Pydantic's lax `float` with `gt=0` and no inf/nan.
fn lax_timeout(value: &Value) -> Result<Option<f64>, &'static str> {
    let number = match value {
        Value::Null => return Ok(None),
        Value::Bool(b) => f64::from(u8::from(*b)),
        Value::Number(n) => n.as_f64().ok_or("Input should be a valid number")?,
        Value::String(text) => match text.trim().parse::<f64>() {
            Ok(n) => n,
            Err(_) => {
                return Err("Input should be a valid number, unable to parse string as a number");
            }
        },
        _ => return Err("Input should be a valid number"),
    };
    if !number.is_finite() {
        return Err("Input should be a finite number");
    }
    if number <= 0.0 {
        return Err("Input should be greater than 0");
    }
    Ok(Some(number))
}

fn optional_str(value: Option<&Value>) -> Result<Option<String>, &'static str> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err("Input should be a valid string"),
    }
}

/// Python's `CommandHandlerSpec.model_validate`, with pydantic's messages.
fn validate_handler(raw: &Value) -> Result<HandlerSpec, Vec<String>> {
    let Some(object) = raw.as_object() else {
        return Err(vec![
            "Input should be a valid dictionary or instance of CommandHandlerSpec".into(),
        ]);
    };
    let mut errors: Vec<String> = Vec::new();
    match object.get("type") {
        None => errors.push("Field required".into()),
        Some(Value::String(t)) if t == "command" => {}
        Some(_) => errors.push("Input should be 'command'".into()),
    }
    let command = match object.get("command") {
        None => {
            errors.push("Field required".into());
            None
        }
        Some(Value::String(text)) => Some(text.clone()),
        Some(_) => {
            errors.push("Input should be a valid string".into());
            None
        }
    };
    let argv = match object.get("argv") {
        None | Some(Value::Null) => None,
        Some(Value::Array(items)) => {
            let mut parts = Vec::new();
            let mut bad = false;
            for item in items {
                match item.as_str() {
                    Some(text) => parts.push(text.to_owned()),
                    None => {
                        errors.push("Input should be a valid string".into());
                        bad = true;
                    }
                }
            }
            if bad {
                None
            } else if parts.is_empty() {
                errors.push(
                    "Value error, argv must be a non-empty list of strings when provided.".into(),
                );
                None
            } else if parts[0].trim().is_empty() {
                errors.push("Value error, argv[0] must be a non-empty executable path.".into());
                None
            } else {
                Some(parts)
            }
        }
        Some(_) => {
            errors.push("Input should be a valid list".into());
            None
        }
    };
    let timeout = match object.get("timeout").map(lax_timeout) {
        None => None,
        Some(Ok(t)) => t,
        Some(Err(e)) => {
            errors.push(e.into());
            None
        }
    };
    let status_message = optional_str(object.get("statusMessage")).unwrap_or_else(|e| {
        errors.push(e.into());
        None
    });
    let on_error_deny = match object.get("onError") {
        None => false,
        Some(Value::String(v)) if v == "continue" => false,
        Some(Value::String(v)) if v == "deny" => true,
        Some(_) => {
            errors.push("Input should be 'continue' or 'deny'".into());
            false
        }
    };
    match object.get("async") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => {}
        Some(Value::Bool(true)) => {
            errors.push("Value error, async command hooks are not yet supported.".into())
        }
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => {}
        Some(Value::Number(n)) if n.as_f64() == Some(1.0) => {
            errors.push("Value error, async command hooks are not yet supported.".into());
        }
        Some(_) => errors.push("Input should be a valid boolean".into()),
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(HandlerSpec {
        command: command.unwrap_or_default(),
        argv,
        timeout,
        status_message,
        on_error_deny,
        legacy: None,
    })
}

const LEGACY_EVENT_MAP: [(&str, HookEvent, Option<&str>); 7] = [
    ("session.start", HookEvent::UserPromptSubmit, None),
    ("user.prompt", HookEvent::UserPromptSubmit, None),
    ("task.complete", HookEvent::Notification, Some("agent_completed")),
    ("session.end", HookEvent::SessionEnd, None),
    ("context.offload", HookEvent::PreCompact, Some("manual")),
    ("context.compact", HookEvent::PreCompact, Some("manual")),
    ("input.required", HookEvent::Notification, Some("agent_needs_input")),
];

/// Python's `migrate_legacy_hooks`: each mapped legacy event becomes a
/// group whose handler runs the legacy command with the legacy payload.
pub fn migrate_legacy_hooks(entries: &[&Map<String, Value>]) -> Document {
    let mut grouped: Document = Vec::new();
    for entry in entries {
        let Some(Value::Array(command)) = entry.get("command") else { continue };
        if command.is_empty() || !command.iter().all(Value::is_string) {
            continue;
        }
        let argv: Vec<String> =
            command.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect();
        let names: Vec<String> = match entry.get("events") {
            None | Some(Value::Null) => {
                LEGACY_EVENT_MAP.iter().map(|(n, _, _)| (*n).to_owned()).collect()
            }
            Some(Value::Array(items)) if items.is_empty() => {
                LEGACY_EVENT_MAP.iter().map(|(n, _, _)| (*n).to_owned()).collect()
            }
            Some(Value::Array(items)) => {
                let mut names: Vec<String> = Vec::new();
                for name in items.iter().filter_map(Value::as_str) {
                    if !names.iter().any(|n| n == name) {
                        names.push(name.to_owned());
                    }
                }
                names
            }
            Some(_) => continue,
        };
        for name in names {
            let Some((_, event, matcher)) = LEGACY_EVENT_MAP.iter().find(|(n, _, _)| *n == name)
            else {
                continue;
            };
            let display = shell_join(&argv);
            let group = MatcherGroup {
                matcher: matcher.map(str::to_owned),
                hooks: vec![HandlerSpec {
                    command: display,
                    argv: Some(argv.clone()),
                    timeout: Some(HOOK_SUBPROCESS_TIMEOUT + 1.0),
                    status_message: None,
                    on_error_deny: false,
                    legacy: Some(LegacyAdapter { event: name.clone(), argv: argv.clone() }),
                }],
            };
            match grouped.iter_mut().find(|(e, _)| e == event) {
                Some((_, groups)) => groups.push(group),
                None => grouped.push((*event, vec![group])),
            }
        }
    }
    grouped
}

fn shell_join(argv: &[String]) -> String {
    argv.iter().map(|a| crate::update::shlex_quote(a)).collect::<Vec<_>>().join(" ")
}

/// Python's `_legacy_payload`: the stdin of a legacy command.
pub fn legacy_payload(event: &str, wire_payload: &Map<String, Value>) -> Vec<u8> {
    let mut payload = Map::new();
    payload.insert("event".into(), json!(event));
    if matches!(event, "session.start" | "task.complete" | "session.end")
        && let Some(Value::String(thread)) = wire_payload.get("session_id")
    {
        payload.insert("thread_id".into(), json!(thread));
    }
    crate::output::py_dumps(&Value::Object(payload)).into_bytes()
}
