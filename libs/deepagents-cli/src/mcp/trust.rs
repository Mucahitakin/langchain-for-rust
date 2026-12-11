//! Trust of project MCP servers: the user's allow and deny lists (Python's
//! `load_mcp_server_trust_lists` and `McpProjectServerApproval` of
//! `model_config.py`), definition fingerprints, Git-common-directory scopes
//! (`_git.find_git_common_dir`), the per-server filter
//! (`filter_trusted_project_servers`), and persisting the prompt's choices.
//!
//! Python also reads a managed (administrator) config with the highest
//! precedence; this port has no managed config, so only the user's
//! `config.toml` and the environment are read.

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use toml_edit::{ArrayOfTables, DocumentMut, Item, Table, value};

use super::config::resolve_mcp_server_env;
use crate::env::Env;

/// `DEEPAGENTS_CODE_DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS`.
pub const DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS: &str =
    "DEEPAGENTS_CODE_DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS";
/// `DEEPAGENTS_CODE_DISABLED_PROJECT_MCP_SERVERS`.
pub const DISABLED_PROJECT_MCP_SERVERS: &str = "DEEPAGENTS_CODE_DISABLED_PROJECT_MCP_SERVERS";
/// The removed `DEEPAGENTS_CODE_ENABLED_PROJECT_MCP_SERVERS`.
pub const LEGACY_ENABLED_PROJECT_MCP_SERVERS: &str = "DEEPAGENTS_CODE_ENABLED_PROJECT_MCP_SERVERS";

// ---------------------------------------------------------------------------
// Paths, Python's `Path.resolve` and `os.path.abspath`
// ---------------------------------------------------------------------------

/// Python's `os.path.abspath`: absolute and lexically normalized, links not
/// followed.
pub fn abspath(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    let mut out = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

/// Python's `Path.resolve()` (not strict): links resolved as far as the
/// path exists, the rest appended lexically.
pub fn resolve(path: &Path) -> PathBuf {
    let absolute = abspath(path);
    if let Ok(real) = dunce::canonicalize(&absolute) {
        return real;
    }
    let mut existing = absolute.clone();
    let mut rest = Vec::new();
    while !existing.exists() {
        match (existing.file_name().map(ToOwned::to_owned), existing.parent()) {
            (Some(name), Some(parent)) => {
                rest.push(name);
                existing = parent.to_path_buf();
            }
            _ => return absolute,
        }
    }
    let mut real = dunce::canonicalize(&existing).unwrap_or(existing);
    for name in rest.iter().rev() {
        real.push(name);
    }
    real
}

/// Python's `Path.expanduser()`.
pub fn expanduser(path: &str, env: &Env) -> PathBuf {
    if (path == "~" || path.starts_with("~/") || path.starts_with("~\\"))
        && let Some(home) = env.home()
    {
        return if path.len() == 1 { home } else { home.join(&path[2..]) };
    }
    PathBuf::from(path)
}

// ---------------------------------------------------------------------------
// Git common directory, Python's `_git.find_git_common_dir`
// ---------------------------------------------------------------------------

fn read_single_git_metadata_line(path: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(path).ok()?;
    let lines: Vec<&str> = raw.lines().collect();
    if lines.len() != 1 {
        return None;
    }
    let value = lines[0].trim();
    if value.is_empty() || value.contains('\0') {
        return None;
    }
    Some(value.to_owned())
}

fn resolve_git_metadata_path(path: &Path, relative_to: &Path) -> Option<PathBuf> {
    let value = read_single_git_metadata_line(path)?;
    let mut candidate = PathBuf::from(value);
    if !candidate.is_absolute() {
        candidate = relative_to.join(candidate);
    }
    dunce::canonicalize(candidate).ok()
}

fn normalize_git_metadata_path(path: &Path, relative_to: &Path) -> Option<PathBuf> {
    let value = read_single_git_metadata_line(path)?;
    let mut candidate = PathBuf::from(value);
    if !candidate.is_absolute() {
        candidate = relative_to.join(candidate);
    }
    Some(abspath(&candidate))
}

pub(crate) fn parse_trusted_git_dir_pointer(git_entry: &Path) -> Option<PathBuf> {
    let value = read_single_git_metadata_line(git_entry)?;
    let pointer = value.strip_prefix("gitdir:")?.trim();
    if pointer.is_empty() {
        return None;
    }
    let mut candidate = PathBuf::from(pointer);
    if !candidate.is_absolute() {
        candidate = git_entry.parent()?.join(candidate);
    }
    let git_dir = dunce::canonicalize(candidate).ok()?;
    git_dir.is_dir().then_some(git_dir)
}

pub(crate) fn is_valid_git_common_dir(path: &Path) -> bool {
    path.is_dir()
        && path.join("HEAD").is_file()
        && path.join("config").is_file()
        && path.join("objects").is_dir()
        && path.join("refs").is_dir()
}

/// Python's `find_git_common_dir`: the validated repository identity shared
/// by a checkout's worktrees.
pub fn find_git_common_dir(path: &Path) -> Option<PathBuf> {
    let root = resolve(path);
    if !root.is_dir() {
        return None;
    }
    if is_valid_git_common_dir(&root) {
        return Some(root);
    }
    let root = dunce::canonicalize(&root).ok()?;
    let git_entry = root.join(".git");
    if git_entry.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        return None;
    }
    if git_entry.is_dir() {
        let common = dunce::canonicalize(&git_entry).ok()?;
        if common != git_entry || !is_valid_git_common_dir(&common) {
            return None;
        }
        return Some(common);
    }
    if !git_entry.is_file() {
        return None;
    }
    let git_dir = parse_trusted_git_dir_pointer(&git_entry)?;
    let common = resolve_git_metadata_path(&git_dir.join("commondir"), &git_dir)?;
    if git_dir.parent() != Some(common.join("worktrees").as_path()) {
        return None;
    }
    if !is_valid_git_common_dir(&common) || !git_dir.join("HEAD").is_file() {
        return None;
    }
    let backlink = normalize_git_metadata_path(&git_dir.join("gitdir"), &git_dir)?;
    (backlink == git_entry).then_some(common)
}

// ---------------------------------------------------------------------------
// Fingerprints
// ---------------------------------------------------------------------------

fn sorted_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for key in keys {
                out.insert(key.clone(), sorted_value(&map[key]));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted_value).collect()),
        other => other.clone(),
    }
}

/// Python's `json.dumps(value, ensure_ascii=False, separators=(",", ":"),
/// sort_keys=True)`.
pub fn canonical_json(value: &Value) -> String {
    serde_json::to_string(&sorted_value(value)).unwrap_or_default()
}

const MCP_LAUNCH_FIELDS: [&str; 4] = ["command", "args", "env", "url"];

fn contains_env_ref(value: &Value) -> bool {
    match value {
        Value::String(s) => s.contains("${"),
        Value::Array(items) => items.iter().any(contains_env_ref),
        Value::Object(map) => map.iter().any(|(k, v)| k.contains("${") || contains_env_ref(v)),
        _ => false,
    }
}

fn effective_mcp_launch_fields(server: &Value, env: &Env) -> Option<Value> {
    let Value::Object(server) = server else { return None };
    let mut launch = Map::new();
    for name in MCP_LAUNCH_FIELDS {
        if let Some(v) = server.get(name) {
            launch.insert(name.into(), v.clone());
        }
    }
    if !contains_env_ref(&Value::Object(launch.clone())) {
        return None;
    }
    Some(match resolve_mcp_server_env("fingerprint", &launch, env) {
        Ok(resolved) => Value::Object(resolved),
        Err(_) => Value::String("<unresolvable>".into()),
    })
}

/// Python's `fingerprint_mcp_server_config`.
pub fn fingerprint_mcp_server_config(server: &Value, env: &Env) -> String {
    let payload = match effective_mcp_launch_fields(server, env) {
        Some(effective) => {
            let mut map = Map::new();
            map.insert("definition".into(), server.clone());
            map.insert("effective".into(), effective);
            Value::Object(map)
        }
        None => server.clone(),
    };
    let digest = Sha256::digest(canonical_json(&payload).as_bytes());
    format!("sha256:{}", hex(&digest))
}

/// Lowercase hex of bytes.
pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

// ---------------------------------------------------------------------------
// Approvals
// ---------------------------------------------------------------------------

/// Python's `McpProjectServerApproval`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Approval {
    /// Exact worktree root or shared Git common directory.
    pub project_root: String,
    /// Server name.
    pub name: String,
    /// Fingerprint of the approved definition.
    pub fingerprint: String,
    /// Whether `project_root` is a Git common directory.
    pub git_common_dir: bool,
}

#[derive(Debug, Clone)]
struct Scope {
    identity: String,
    git_common_dir: bool,
}

fn normalize_scope(project_root: &Path, share_across_worktrees: bool) -> Scope {
    let resolved = resolve(project_root);
    if share_across_worktrees && let Some(common) = find_git_common_dir(&resolved) {
        return Scope { identity: common.display().to_string(), git_common_dir: true };
    }
    Scope { identity: resolved.display().to_string(), git_common_dir: false }
}

fn uses_remote_transport(server: &Value) -> bool {
    let Value::Object(server) = server else { return false };
    if server.contains_key("command") {
        return false;
    }
    let Some(url) = server.get("url").and_then(Value::as_str) else { return false };
    if url.contains("${") {
        return false;
    }
    let transport = server
        .get("type")
        .filter(|v| super::config::py_truthy(v))
        .or_else(|| server.get("transport"))
        .filter(|v| super::config::py_truthy(v));
    match transport {
        None => true,
        Some(Value::String(t)) => {
            ["http", "sse", "streamable_http", "streamable-http"].contains(&t.as_str())
        }
        Some(_) => false,
    }
}

impl Approval {
    fn for_scope(scope: &Scope, name: &str, server: &Value, env: &Env) -> Self {
        Self {
            project_root: scope.identity.clone(),
            name: name.trim().to_owned(),
            fingerprint: fingerprint_mcp_server_config(server, env),
            git_common_dir: scope.git_common_dir,
        }
    }

    /// Python's `McpProjectServerApproval.create`.
    pub fn create(project_root: &Path, name: &str, server: &Value, env: &Env) -> Self {
        let scope = normalize_scope(project_root, uses_remote_transport(server));
        Self::for_scope(&scope, name, server, env)
    }

    /// Python's `McpProjectServerApproval.from_toml`.
    pub fn from_toml(item: &Value, env: &Env) -> Option<Self> {
        let text =
            |key: &str| item.get(key).and_then(Value::as_str).filter(|s| !s.trim().is_empty());
        let (project_root, name, fingerprint) =
            (text("project_root")?, text("name")?, text("fingerprint")?);
        let git_common_dir = match item.get("git_common_dir") {
            None => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return None,
        };
        let (root, is_common) = if git_common_dir {
            let expanded = expanduser(project_root, env);
            if !expanded.is_absolute() {
                tracing::warn!(
                    "Persisted MCP Git identity {project_root} is not absolute; dropping approval"
                );
                return None;
            }
            (abspath(&expanded).display().to_string(), true)
        } else {
            let scope = normalize_scope(&expanduser(project_root, env), false);
            (scope.identity, scope.git_common_dir)
        };
        Some(Self {
            project_root: root,
            name: name.trim().to_owned(),
            fingerprint: fingerprint.trim().to_owned(),
            git_common_dir: is_common,
        })
    }

    fn as_toml(&self) -> Table {
        let mut table = Table::new();
        table.insert("project_root", value(self.project_root.as_str()));
        table.insert("name", value(self.name.as_str()));
        table.insert("fingerprint", value(self.fingerprint.as_str()));
        if self.git_common_dir {
            table.insert("git_common_dir", value(true));
        }
        table
    }
}

// ---------------------------------------------------------------------------
// Trust lists
// ---------------------------------------------------------------------------

/// Python's `McpServerTrustLists`.
#[derive(Debug, Clone, Default)]
pub struct TrustLists {
    /// Env-approved names.
    pub enabled: BTreeSet<String>,
    /// Always-rejected names.
    pub disabled: BTreeSet<String>,
    /// Why the policy could not be fully read; fail closed when set.
    pub read_error: Option<String>,
    /// Scoped approvals from `config.toml`.
    pub approvals: BTreeSet<Approval>,
    /// Names of the ignored legacy `[mcp].enabled_project_servers`.
    pub legacy_ignored: BTreeSet<String>,
    /// Whether the removed env variable is set.
    pub legacy_env_ignored: bool,
    /// Malformed approval rows dropped.
    pub malformed_approvals: usize,
}

impl TrustLists {
    /// Python's `load_failed`.
    pub fn load_failed(&self) -> bool {
        self.read_error.is_some()
    }

    /// Python's `is_enabled`.
    pub fn is_enabled(&self, name: &str, project_root: &Path, server: &Value, env: &Env) -> bool {
        if name.trim().is_empty() || self.disabled.contains(name) {
            return false;
        }
        if self.enabled.contains(name) {
            return true;
        }
        let approval = Approval::create(project_root, name, server, env);
        if self.approvals.contains(&approval) {
            return true;
        }
        if !approval.git_common_dir {
            return false;
        }
        let legacy = normalize_scope(project_root, false);
        self.approvals.contains(&Approval::for_scope(&legacy, name, server, env))
    }

    fn finish(mut self) -> Self {
        let disabled = self.disabled.clone();
        self.enabled.retain(|n| !disabled.contains(n));
        self.approvals.retain(|a| !disabled.contains(&a.name));
        self
    }
}

fn parse_csv_env(env: &Env, name: &str) -> Option<Vec<String>> {
    let raw = env.get(name)?;
    Some(raw.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect())
}

/// Python's `type(value).__name__` of a TOML value.
pub fn toml_type_name(value: &Value) -> &'static str {
    super::config::py_type_name(value)
}

/// Python's `_toml_str_list`: `(names, malformed)`.
fn toml_str_list(value: Option<&Value>, key: &str, path: &Path) -> (Vec<String>, bool) {
    match value {
        None => (Vec::new(), false),
        Some(Value::String(s)) => (
            s.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect(),
            false,
        ),
        Some(Value::Array(items)) => {
            let names: Vec<String> = items
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if names.len() != items.len() {
                tracing::warn!(
                    "[mcp].{key} in {}: ignored {} non-string or empty entries",
                    path.display(),
                    items.len() - names.len()
                );
            }
            (names, false)
        }
        Some(other) => {
            tracing::warn!(
                "[mcp].{key} in {} should be a list of strings, got {}; ignoring it",
                path.display(),
                toml_type_name(other)
            );
            (Vec::new(), true)
        }
    }
}

fn toml_project_server_approvals(value: Option<&Value>, env: &Env) -> (Vec<Approval>, usize) {
    match value {
        None => (Vec::new(), 0),
        Some(Value::Array(items)) => {
            let mut approvals = Vec::new();
            let mut dropped = 0;
            for item in items {
                match item.is_object().then(|| Approval::from_toml(item, env)).flatten() {
                    Some(approval) => approvals.push(approval),
                    None => dropped += 1,
                }
            }
            (approvals, dropped)
        }
        Some(_) => (Vec::new(), 1),
    }
}

/// `config.toml` as JSON: `Ok(None)` when missing; the parse or read error.
pub fn read_user_config(path: &Path) -> Result<Option<Value>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let doc = text.parse::<DocumentMut>().map_err(|e| e.to_string().trim().to_owned())?;
    Ok(Some(crate::config::item_to_json(doc.as_item())))
}

/// Python's `load_mcp_server_trust_lists` (without a managed config).
pub fn load_trust_lists(config_path: &Path, env: &Env) -> TrustLists {
    let mut lists = TrustLists::default();
    let mut read_errors = Vec::new();
    let data = match read_user_config(config_path) {
        Ok(data) => data.unwrap_or(Value::Object(Map::new())),
        Err(detail) => {
            tracing::warn!(
                "Could not read {} for MCP server trust lists; treating project configs as \
                 untrusted",
                config_path.display()
            );
            read_errors.push(format!(
                "Could not read MCP trust lists from {}: {detail}",
                config_path.display()
            ));
            Value::Object(Map::new())
        }
    };
    let section = match data.get("mcp") {
        None => None,
        Some(Value::Object(map)) => Some(map.clone()),
        Some(other) => {
            tracing::warn!(
                "[mcp] in {} should be a table, got {}; treating project configs as untrusted",
                config_path.display(),
                toml_type_name(other)
            );
            if read_errors.is_empty() {
                read_errors.push(format!(
                    "[mcp] in {} must be a table, got {}",
                    config_path.display(),
                    toml_type_name(other)
                ));
            }
            None
        }
    };
    let mut user_approvals = Vec::new();
    let mut user_disabled = Vec::new();
    if let Some(section) = &section {
        let (approvals, dropped) =
            toml_project_server_approvals(section.get("enabled_project_server_approvals"), env);
        user_approvals = approvals;
        lists.malformed_approvals = dropped;
        let (names, malformed) = toml_str_list(
            section.get("disabled_project_servers"),
            "disabled_project_servers",
            config_path,
        );
        if malformed && read_errors.is_empty() {
            read_errors.push(format!(
                "[mcp].disabled_project_servers in {} must be a list of strings; refusing to \
                 proceed with an unenforced deny list",
                config_path.display()
            ));
        }
        user_disabled = names;
        let (legacy, _) = toml_str_list(
            section.get("enabled_project_servers"),
            "enabled_project_servers",
            config_path,
        );
        if !legacy.is_empty() {
            tracing::warn!(
                "[mcp].enabled_project_servers in {} is ignored; run the project MCP approval \
                 prompt again to save project-scoped approvals",
                config_path.display()
            );
        }
        lists.legacy_ignored = legacy.into_iter().collect();
    }
    lists.enabled = parse_csv_env(env, DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS)
        .unwrap_or_default()
        .into_iter()
        .collect();
    lists.disabled = user_disabled.into_iter().collect();
    if let Some(names) = parse_csv_env(env, DISABLED_PROJECT_MCP_SERVERS) {
        lists.disabled.extend(names);
    }
    lists.legacy_env_ignored = env.contains(LEGACY_ENABLED_PROJECT_MCP_SERVERS);
    if lists.legacy_env_ignored {
        tracing::warn!(
            "{LEGACY_ENABLED_PROJECT_MCP_SERVERS} is no longer used; it was renamed to \
             {DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS}"
        );
    }
    if read_errors.is_empty() {
        lists.approvals = user_approvals.into_iter().collect();
    }
    lists.read_error = (!read_errors.is_empty()).then(|| read_errors.join("; "));
    lists.finish()
}

/// Python's `filter_trusted_project_servers`.
pub fn filter_trusted_project_servers(
    servers: &Map<String, Value>,
    lists: &TrustLists,
    project_root: &Path,
    config_trusted: bool,
    env: &Env,
) -> Map<String, Value> {
    let mut kept = Map::new();
    for (name, server) in servers {
        if lists.disabled.contains(name) {
            continue;
        }
        if config_trusted || lists.is_enabled(name, project_root, server, env) {
            kept.insert(name.clone(), server.clone());
        }
    }
    kept
}

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

pub(crate) fn load_doc(path: &Path) -> Result<DocumentMut, String> {
    if !path.exists() {
        return Ok(DocumentMut::new());
    }
    std::fs::read_to_string(path)
        .map_err(|e| e.to_string())?
        .parse::<DocumentMut>()
        .map_err(|e| e.to_string())
}

pub(crate) fn write_doc(path: &Path, doc: &DocumentMut) -> Result<(), String> {
    let parent = path.parent().ok_or("the config file has no directory")?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let mut bytes = [0u8; 8];
    let _ = getrandom::fill(&mut bytes);
    let tmp = parent.join(format!("tmp{}.tmp", hex(&bytes)));
    std::fs::write(&tmp, doc.to_string()).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        e.to_string()
    })
}

fn mcp_table(doc: &mut DocumentMut) -> &mut Table {
    if !doc.get("mcp").is_some_and(Item::is_table) {
        let mut table = Table::new();
        table.set_implicit(true);
        doc.insert("mcp", Item::Table(table));
    }
    doc["mcp"].as_table_mut().unwrap_or_else(|| unreachable!())
}

/// Python's `add_enabled_project_mcp_servers`: remembers the definitions of
/// `names` for `project_root`; false on failure (logged).
pub fn add_enabled_project_mcp_servers(
    names: &[String],
    config_path: &Path,
    project_root: &Path,
    server_configs: &Map<String, Value>,
    env: &Env,
) -> bool {
    let clean: Vec<String> =
        names.iter().map(|n| n.trim().to_owned()).filter(|n| !n.is_empty()).collect();
    if clean.is_empty() {
        return true;
    }
    let mut to_add = Vec::new();
    for name in &clean {
        let Some(server) = server_configs.get(name) else {
            tracing::error!("Cannot save unknown project MCP server {name:?}");
            return false;
        };
        to_add.push(Approval::create(project_root, name, server, env));
    }
    let result = (|| -> Result<(), String> {
        let mut doc = load_doc(config_path)?;
        let data = crate::config::item_to_json(doc.as_item());
        let existing_section = data.get("mcp").and_then(Value::as_object).cloned();
        let (existing, _) = toml_project_server_approvals(
            existing_section.as_ref().and_then(|s| s.get("enabled_project_server_approvals")),
            env,
        );
        let merged: BTreeSet<Approval> = existing.into_iter().chain(to_add).collect();
        let legacy = existing_section.as_ref().map(|s| {
            toml_str_list(s.get("enabled_project_servers"), "enabled_project_servers", config_path)
        });
        let table = mcp_table(&mut doc);
        let mut rows = ArrayOfTables::new();
        for approval in &merged {
            rows.push(approval.as_toml());
        }
        table.insert("enabled_project_server_approvals", Item::ArrayOfTables(rows));
        if let Some((legacy, false)) = legacy
            && !legacy.is_empty()
        {
            let remaining: Vec<&String> = legacy.iter().filter(|n| !clean.contains(n)).collect();
            if remaining.is_empty() {
                table.remove("enabled_project_servers");
            } else {
                let mut array = toml_edit::Array::new();
                for name in remaining {
                    array.push(name.as_str());
                }
                table.insert("enabled_project_servers", value(array));
            }
        }
        write_doc(config_path, &doc)
    })();
    match result {
        Ok(()) => true,
        Err(e) => {
            tracing::error!(
                "Could not save enabled project MCP servers to {}: {e}",
                config_path.display()
            );
            false
        }
    }
}

/// Python's `add_disabled_project_mcp_servers`.
pub fn add_disabled_project_mcp_servers(names: &[String], config_path: &Path) -> bool {
    let clean: BTreeSet<String> =
        names.iter().map(|n| n.trim().to_owned()).filter(|n| !n.is_empty()).collect();
    if clean.is_empty() {
        return true;
    }
    let result = (|| -> Result<(), String> {
        let mut doc = load_doc(config_path)?;
        let data = crate::config::item_to_json(doc.as_item());
        let section = match data.get("mcp") {
            None => Map::new(),
            Some(Value::Object(map)) => map.clone(),
            Some(_) => return Err("Cannot update project MCP denials: [mcp] is not a table".into()),
        };
        let current = section.get("disabled_project_servers");
        let (existing, malformed) = toml_str_list(current, "disabled_project_servers", config_path);
        if malformed {
            return Err("Cannot update malformed project MCP denials".into());
        }
        let merged: BTreeSet<String> = existing.into_iter().chain(clean).collect();
        let merged: Vec<String> = merged.into_iter().collect();
        if current == Some(&Value::Array(merged.iter().cloned().map(Value::String).collect())) {
            return Ok(());
        }
        let mut array = toml_edit::Array::new();
        for name in &merged {
            array.push(name.as_str());
        }
        mcp_table(&mut doc).insert("disabled_project_servers", value(array));
        write_doc(config_path, &doc)
    })();
    match result {
        Ok(()) => true,
        Err(e) => {
            tracing::warn!("Could not save project MCP denials: {e}");
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Disabled servers, Python's `mcp_disabled.py`
// ---------------------------------------------------------------------------

/// Python's `get_disabled_servers` (user config only): `[mcp].disabled_servers`,
/// else the legacy `[mcp_disabled].servers`.
pub fn get_disabled_servers(config_path: &Path) -> BTreeSet<String> {
    let data = match read_user_config(config_path) {
        Ok(Some(data)) => data,
        Ok(None) => return BTreeSet::new(),
        Err(detail) => {
            tracing::warn!(
                "Could not read MCP disabled config at {}: {detail}",
                config_path.display()
            );
            return BTreeSet::new();
        }
    };
    for (section, key) in [("mcp", "disabled_servers"), ("mcp_disabled", "servers")] {
        if let Some(Value::Array(items)) = data.get(section).and_then(|s| s.get(key)) {
            return items
                .iter()
                .filter_map(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
        }
    }
    BTreeSet::new()
}
