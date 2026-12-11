//! `/reload` and `/restart` support: Python's `reload_from_environment`
//! change list, the managed-policy block, plugin fingerprints and the MCP
//! server-change report.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::config::Config;
use crate::env::Env;
use crate::mcp::tools::McpServerInfo;
use crate::skills::plugins::{PluginDiscoveryResult, PluginInstance, PluginManifest};

/// Python's `MANAGED_RELOAD_BLOCKED_PREFIX`.
pub const MANAGED_RELOAD_BLOCKED_PREFIX: &str = "Kept previous settings: ";

/// The settings `/reload` refreshes, Python's `_RELOAD_CHANGE_FIELDS`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReloadValues {
    /// `openai_api_key`.
    pub openai_api_key: Option<String>,
    /// `anthropic_api_key`.
    pub anthropic_api_key: Option<String>,
    /// `google_api_key`.
    pub google_api_key: Option<String>,
    /// `nvidia_api_key`.
    pub nvidia_api_key: Option<String>,
    /// `tavily_api_key`.
    pub tavily_api_key: Option<String>,
    /// `google_cloud_project`.
    pub google_cloud_project: Option<String>,
    /// `google_cloud_location`.
    pub google_cloud_location: Option<String>,
    /// `deepagents_langchain_project`.
    pub deepagents_langchain_project: Option<String>,
    /// `project_root`.
    pub project_root: Option<PathBuf>,
    /// `shell_allow_list` (Python's list, `["__ALL__"]` for all).
    pub shell_allow_list: Option<Vec<String>>,
    /// `extra_skills_dirs`.
    pub extra_skills_dirs: Option<Vec<PathBuf>>,
}

/// Python's `_resolve_env_var_from`: the `DEEPAGENTS_CODE_` name first.
fn resolve_env_var_from(env: &Env, name: &str) -> Option<String> {
    const PREFIX: &str = "DEEPAGENTS_CODE_";
    if !name.starts_with(PREFIX) {
        let prefixed = format!("{PREFIX}{name}");
        if env.contains(&prefixed) {
            return env.get(&prefixed).filter(|v| !v.is_empty()).map(str::to_owned);
        }
    }
    env.get(name).filter(|v| !v.is_empty()).map(str::to_owned)
}

/// Python's `_reload_values`: the reloadable settings `env` and `config`
/// resolve to for `cwd`. `cli_shell_allow_list` is `--shell-allow-list`,
/// which outranks a reload; `previous` covers values that fail to parse.
pub fn reload_values(
    env: &Env,
    config: &Config,
    cwd: &Path,
    cli_shell_allow_list: Option<&str>,
    previous: &ReloadValues,
) -> ReloadValues {
    use crate::shell::{parse_shell_allow_list, parse_shell_allow_list_items};
    let names = |list: Option<crate::shell::ShellAllowList>| list.map(|l| l.names());
    let shell_allow_list = if let Some(raw) = cli_shell_allow_list {
        parse_shell_allow_list(Some(raw))
            .map(names)
            .unwrap_or_else(|_| previous.shell_allow_list.clone())
    } else if let Some(raw) = env.get("DEEPAGENTS_CODE_SHELL_ALLOW_LIST").filter(|v| !v.is_empty())
    {
        match parse_shell_allow_list(Some(raw)) {
            Ok(list) => names(list),
            Err(_) => {
                tracing::warn!(
                    "Invalid DEEPAGENTS_CODE_SHELL_ALLOW_LIST during reload; keeping previous value"
                );
                previous.shell_allow_list.clone()
            }
        }
    } else {
        match &config.shell_allow_list {
            Some(items) => {
                parse_shell_allow_list_items(&items.iter().map(String::as_str).collect::<Vec<_>>())
                    .map(names)
                    .unwrap_or_else(|_| previous.shell_allow_list.clone())
            }
            None => None,
        }
    };
    ReloadValues {
        openai_api_key: resolve_env_var_from(env, "OPENAI_API_KEY"),
        anthropic_api_key: resolve_env_var_from(env, "ANTHROPIC_API_KEY"),
        google_api_key: resolve_env_var_from(env, "GOOGLE_API_KEY"),
        nvidia_api_key: resolve_env_var_from(env, "NVIDIA_API_KEY"),
        tavily_api_key: resolve_env_var_from(env, "TAVILY_API_KEY"),
        google_cloud_project: resolve_env_var_from(env, "GOOGLE_CLOUD_PROJECT"),
        google_cloud_location: resolve_env_var_from(env, "GOOGLE_CLOUD_LOCATION"),
        deepagents_langchain_project: resolve_env_var_from(
            env,
            "DEEPAGENTS_CODE_LANGSMITH_PROJECT",
        ),
        project_root: crate::paths::find_project_root(cwd),
        shell_allow_list,
        extra_skills_dirs: crate::skills::invocation::configured_extra_skill_dirs(config, env, cwd),
    }
}

/// Python's `repr` of a `str`.
/// Python's `repr` of a `str`.
pub fn py_str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `repr` of a `Path`: `PosixPath('/a')` or `WindowsPath('C:/a')`.
fn py_path_repr(path: &Path) -> String {
    let posix = path.display().to_string();
    if cfg!(windows) {
        format!("WindowsPath({})", py_str_repr(&posix.replace('\\', "/")))
    } else {
        format!("PosixPath({})", py_str_repr(&posix))
    }
}

fn py_list<T>(items: Option<&Vec<T>>, repr: impl Fn(&T) -> String) -> String {
    match items {
        None => "None".into(),
        Some(items) => format!("[{}]", items.iter().map(repr).collect::<Vec<_>>().join(", ")),
    }
}

/// Python's `_format_reload_changes`: `field: old -> new` for every changed
/// setting, API keys shown as `set`/`unset`.
pub fn format_reload_changes(previous: &ReloadValues, refreshed: &ReloadValues) -> Vec<String> {
    let key = |v: &Option<String>| if v.is_some() { "set" } else { "unset" }.to_owned();
    let text = |v: &Option<String>| v.clone().unwrap_or_else(|| "None".into());
    let path = |v: &Option<PathBuf>| v.as_ref().map_or("None".into(), |p| p.display().to_string());
    let fields: [(&str, String, String, bool); 11] = [
        (
            "openai_api_key",
            key(&previous.openai_api_key),
            key(&refreshed.openai_api_key),
            previous.openai_api_key != refreshed.openai_api_key,
        ),
        (
            "anthropic_api_key",
            key(&previous.anthropic_api_key),
            key(&refreshed.anthropic_api_key),
            previous.anthropic_api_key != refreshed.anthropic_api_key,
        ),
        (
            "google_api_key",
            key(&previous.google_api_key),
            key(&refreshed.google_api_key),
            previous.google_api_key != refreshed.google_api_key,
        ),
        (
            "nvidia_api_key",
            key(&previous.nvidia_api_key),
            key(&refreshed.nvidia_api_key),
            previous.nvidia_api_key != refreshed.nvidia_api_key,
        ),
        (
            "tavily_api_key",
            key(&previous.tavily_api_key),
            key(&refreshed.tavily_api_key),
            previous.tavily_api_key != refreshed.tavily_api_key,
        ),
        (
            "google_cloud_project",
            text(&previous.google_cloud_project),
            text(&refreshed.google_cloud_project),
            previous.google_cloud_project != refreshed.google_cloud_project,
        ),
        (
            "google_cloud_location",
            text(&previous.google_cloud_location),
            text(&refreshed.google_cloud_location),
            previous.google_cloud_location != refreshed.google_cloud_location,
        ),
        (
            "deepagents_langchain_project",
            text(&previous.deepagents_langchain_project),
            text(&refreshed.deepagents_langchain_project),
            previous.deepagents_langchain_project != refreshed.deepagents_langchain_project,
        ),
        (
            "project_root",
            path(&previous.project_root),
            path(&refreshed.project_root),
            previous.project_root != refreshed.project_root,
        ),
        (
            "shell_allow_list",
            py_list(previous.shell_allow_list.as_ref(), |s| py_str_repr(s)),
            py_list(refreshed.shell_allow_list.as_ref(), |s| py_str_repr(s)),
            previous.shell_allow_list != refreshed.shell_allow_list,
        ),
        (
            "extra_skills_dirs",
            py_list(previous.extra_skills_dirs.as_ref(), |p| py_path_repr(p)),
            py_list(refreshed.extra_skills_dirs.as_ref(), |p| py_path_repr(p)),
            previous.extra_skills_dirs != refreshed.extra_skills_dirs,
        ),
    ];
    fields
        .into_iter()
        .filter(|(_, _, _, changed)| *changed)
        .map(|(field, old, new, _)| format!("{field}: {old} -> {new}"))
        .collect()
}

/// Python's `managed_reload_block`: the managed-policy notice a reload
/// reported, if any.
pub fn managed_reload_block(changes: &[String]) -> Option<&str> {
    changes.iter().find(|c| c.starts_with(MANAGED_RELOAD_BLOCKED_PREFIX)).map(String::as_str)
}

/// Python's `ManagedConfigError(status)` message for an unusable managed
/// source.
pub fn managed_status_error(status: &crate::configuration::ProviderStatus) -> String {
    use crate::configuration::ProviderHealth;
    let path = status
        .path
        .clone()
        .unwrap_or_else(crate::configuration::managed_config_path)
        .display()
        .to_string();
    let detail = status.detail.as_ref().map(|d| format!(": {d}")).unwrap_or_default();
    if status.health == ProviderHealth::Indeterminate {
        format!(
            "Managed config location could not be determined{detail}. Ask your \
             administrator to verify the managed-config path."
        )
    } else if let Some(remote) = &status.remote_source {
        let action = if status.health == ProviderHealth::Corrupt {
            "repair the managed-config document published there"
        } else {
            "verify that the managed-config source is reachable"
        };
        format!(
            "Managed config at {path} points to {remote}, which is {}{detail}. Ask your \
             administrator to {action}.",
            status.health.value()
        )
    } else {
        format!(
            "Managed config at {path} is {}{detail}. Ask your administrator to repair or \
             remove the file.",
            status.health.value()
        )
    }
}

/// Python's `get_healthy_managed_snapshot` failure text
/// (`ManagedConfigError` / `ManagedPolicyError`), or `None` when the managed
/// policy is enforceable.
pub async fn managed_policy_error(env: &Env, cwd: &Path) -> Option<String> {
    use crate::configuration::{load_managed_snapshot, managed_snapshot_health};
    let snapshot = load_managed_snapshot().await;
    let health = managed_snapshot_health(&snapshot, env, cwd);
    let status = &health.status;
    let path = status
        .path
        .clone()
        .unwrap_or_else(crate::configuration::managed_config_path)
        .display()
        .to_string();
    if !status.usable() {
        return Some(managed_status_error(status));
    }
    if !health.violations.is_empty() {
        let location = match &status.remote_source {
            Some(remote) => format!("{path} points to {remote}, which"),
            None => path,
        };
        return Some(format!(
            "Managed config at {location} rejects {}. Ask your administrator to correct the \
             value.",
            health.violations.join(", ")
        ));
    }
    None
}

// ---------------------------------------------------------------------------
// MCP server changes
// ---------------------------------------------------------------------------

/// Python's `_format_mcp_server_changes`: the `/reload` MCP summary.
pub fn format_mcp_server_changes(
    previous: Option<&[McpServerInfo]>,
    current: Option<&[McpServerInfo]>,
    error: Option<&str>,
    arrow: &str,
) -> String {
    let Some(current) = current else {
        let detail = error.map(|e| format!(" ({e})")).unwrap_or_default();
        return format!("MCP server changes couldn't be determined{detail}; use /mcp to check.");
    };
    let servers: BTreeMap<&str, &McpServerInfo> =
        current.iter().filter(|s| s.transport != "config").map(|s| (s.name.as_str(), s)).collect();
    let config_errors: BTreeSet<&str> =
        current.iter().filter(|s| s.transport == "config").map(|s| s.name.as_str()).collect();
    let Some(previous) = previous else {
        let usable: Vec<&str> =
            servers.iter().filter(|(_, s)| s.status == "ok").map(|(n, _)| *n).collect();
        let mut unusable: Vec<String> = servers
            .iter()
            .filter(|(_, s)| s.status != "ok")
            .map(|(n, s)| format!("{n} ({})", s.status))
            .collect();
        unusable.sort();
        let usable = if usable.is_empty() { "none".to_owned() } else { usable.join(", ") };
        let mut parts = vec![format!("currently loaded: {usable}")];
        if !unusable.is_empty() {
            parts.push(format!("unavailable: {}", unusable.join(", ")));
        }
        if !config_errors.is_empty() {
            parts.push(format!(
                "config errors: {}",
                config_errors.iter().copied().collect::<Vec<_>>().join(", ")
            ));
        }
        return format!(
            "MCP server changes couldn't be determined (no baseline metadata); {}.",
            parts.join("; ")
        );
    };
    let before: BTreeMap<&str, &McpServerInfo> =
        previous.iter().filter(|s| s.transport != "config").map(|s| (s.name.as_str(), s)).collect();
    let before_config_errors: BTreeSet<&str> =
        previous.iter().filter(|s| s.transport == "config").map(|s| s.name.as_str()).collect();
    let pick = |f: &dyn Fn(&str, &McpServerInfo) -> bool| -> Vec<&str> {
        servers.iter().filter(|(n, s)| f(n, s)).map(|(n, _)| *n).collect()
    };
    let loaded = pick(&|n, s| !before.contains_key(n) && s.status == "ok");
    let removed: Vec<&str> = before.keys().filter(|n| !servers.contains_key(*n)).copied().collect();
    let failing =
        pick(&|n, s| s.status == "error" && before.get(n).is_none_or(|b| b.status != "error"));
    let needs_approval = pick(&|n, s| {
        s.status == "untrusted" && before.get(n).is_none_or(|b| b.status != "untrusted")
    });
    let unavailable = pick(&|n, s| {
        !before.contains_key(n)
            && s.status != "ok"
            && s.status != "error"
            && !needs_approval.contains(&n)
    });
    let recovered = pick(&|n, s| {
        s.status == "ok" && before.get(n).map_or(s.status.as_str(), |b| b.status.as_str()) != "ok"
    });
    let status_changed = pick(&|n, s| {
        before.get(n).is_some_and(|b| b.status != s.status)
            && !failing.contains(&n)
            && !recovered.contains(&n)
            && !needs_approval.contains(&n)
    });
    let reconfigured = pick(&|n, s| {
        before.get(n).is_some_and(|b| {
            b.status == s.status && (b.transport != s.transport || b.tools.len() != s.tools.len())
        })
    });
    let new_config_errors: Vec<&str> =
        config_errors.iter().filter(|n| !before_config_errors.contains(*n)).copied().collect();
    let resolved_config_errors: Vec<&str> =
        before_config_errors.iter().filter(|n| !config_errors.contains(*n)).copied().collect();
    let reported: BTreeSet<&str> = [
        &loaded,
        &needs_approval,
        &failing,
        &unavailable,
        &recovered,
        &status_changed,
        &reconfigured,
    ]
    .into_iter()
    .flatten()
    .copied()
    .collect();
    let mut stuck: Vec<&str> = servers
        .iter()
        .filter(|(n, s)| {
            !reported.contains(*n)
                && (s.status == "error" || s.status == "untrusted" || s.needs_attention())
        })
        .map(|(n, _)| *n)
        .chain(config_errors.intersection(&before_config_errors).copied())
        .collect();
    stuck.sort_unstable();
    let any = !(loaded.is_empty()
        && removed.is_empty()
        && needs_approval.is_empty()
        && failing.is_empty()
        && unavailable.is_empty()
        && recovered.is_empty()
        && status_changed.is_empty()
        && reconfigured.is_empty()
        && new_config_errors.is_empty()
        && resolved_config_errors.is_empty());
    if !any {
        if !stuck.is_empty() {
            return format!(
                "MCP server changes: no metadata changes detected (still needs attention: {}; \
                 use /mcp).",
                stuck.join(", ")
            );
        }
        return "MCP server changes: no metadata changes detected.".into();
    }
    let mut lines = vec!["MCP server changes:".to_owned()];
    if !loaded.is_empty() {
        lines.push(format!("  - Loaded: {}", loaded.join(", ")));
    }
    if !removed.is_empty() {
        lines.push(format!("  - Removed: {}", removed.join(", ")));
    }
    if !needs_approval.is_empty() {
        lines.push(format!(
            "  - Needs approval: {} (restart to review project MCP servers, or launch with \
             --trust-project-mcp)",
            needs_approval.join(", ")
        ));
    }
    if !failing.is_empty() {
        lines.push(format!("  - Failed to load: {} (use /mcp for details)", failing.join(", ")));
    }
    if !unavailable.is_empty() {
        let statuses: Vec<String> = unavailable
            .iter()
            .filter_map(|n| servers.get(n).map(|s| format!("{n} ({})", s.status)))
            .collect();
        lines.push(format!("  - Unavailable: {} (use /mcp for details)", statuses.join(", ")));
    }
    if !recovered.is_empty() {
        lines.push(format!("  - Recovered: {}", recovered.join(", ")));
    }
    if !status_changed.is_empty() {
        let transitions: Vec<String> = status_changed
            .iter()
            .filter_map(|n| {
                Some(format!("{n} ({} {arrow} {})", before.get(n)?.status, servers.get(n)?.status))
            })
            .collect();
        lines.push(format!("  - Status changed: {}", transitions.join(", ")));
    }
    if !reconfigured.is_empty() {
        let edits: Vec<String> = reconfigured
            .iter()
            .filter_map(|n| {
                let (was, now) = (before.get(n)?, servers.get(n)?);
                Some(if was.transport == now.transport {
                    format!("{n} ({} {arrow} {} tools)", was.tools.len(), now.tools.len())
                } else {
                    format!("{n} ({} {arrow} {})", was.transport, now.transport)
                })
            })
            .collect();
        lines.push(format!("  - Reconfigured: {}", edits.join(", ")));
    }
    if !new_config_errors.is_empty() {
        lines.push(format!("  - Config errors: {}", new_config_errors.join(", ")));
    }
    if !resolved_config_errors.is_empty() {
        lines.push(format!("  - Resolved config errors: {}", resolved_config_errors.join(", ")));
    }
    if !stuck.is_empty() {
        lines.push(format!("  - Still needs attention: {} (use /mcp)", stuck.join(", ")));
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Plugin fingerprints
// ---------------------------------------------------------------------------

/// Python's `_MAX_PLUGIN_FINGERPRINT_ENTRIES`.
const MAX_PLUGIN_FINGERPRINT_ENTRIES: usize = 10_000;
/// Python's `_UNREADABLE_PLUGIN_FINGERPRINT_STAT`.
const UNREADABLE: i128 = -1;
/// Python's `_TRUNCATED_PLUGIN_FINGERPRINT_STAT`.
const TRUNCATED: i128 = -2;

/// One component entry, Python's `_PathStat`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct PathStat {
    /// The path.
    pub path: String,
    /// Modification time in nanoseconds, or a negative sentinel.
    pub mtime_ns: i128,
    /// Size in bytes, or a negative sentinel.
    pub size: i128,
}

/// A plugin's reload fingerprint, Python's `_PluginFingerprint`.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginFingerprint {
    /// The version.
    pub version: Option<String>,
    /// The manifest.
    pub manifest: Option<PluginManifest>,
    /// The component entries.
    pub components: Vec<PathStat>,
}

/// Fingerprints keyed by plugin id.
pub type PluginFingerprints = BTreeMap<String, PluginFingerprint>;

fn stat_of(path: &Path, meta: &std::fs::Metadata) -> PathStat {
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| i128::try_from(d.as_nanos()).unwrap_or(i128::MAX));
    PathStat { path: path.display().to_string(), mtime_ns, size: i128::from(meta.len()) }
}

fn sentinel(path: &Path, value: i128) -> PathStat {
    PathStat { path: path.display().to_string(), mtime_ns: value, size: value }
}

/// Python's `_fingerprint_component_paths`: bounded path/mtime/size
/// entries under the component paths, never following symlinks or leaving
/// the plugin root.
pub fn fingerprint_component_paths(plugin_root: &Path, paths: &[PathBuf]) -> Vec<PathStat> {
    let mut entries: Vec<PathStat> = Vec::new();
    let mut visited = 0usize;
    let not_found = |e: &std::io::Error| e.kind() == std::io::ErrorKind::NotFound;
    let resolved_root = match std::fs::canonicalize(plugin_root) {
        Ok(root) => root,
        Err(e) => {
            tracing::warn!("Unreadable component path {}: {e}", plugin_root.display());
            entries.push(sentinel(plugin_root, UNREADABLE));
            return entries;
        }
    };
    let mut consume = |target: &Path, entries: &mut Vec<PathStat>| -> bool {
        if visited >= MAX_PLUGIN_FINGERPRINT_ENTRIES {
            tracing::warn!(
                "Plugin component fingerprint exceeded {MAX_PLUGIN_FINGERPRINT_ENTRIES} entries \
                 at {}",
                target.display()
            );
            entries.push(sentinel(target, TRUNCATED));
            return false;
        }
        visited += 1;
        true
    };
    'paths: for path in paths {
        if !consume(path, &mut entries) {
            break;
        }
        let resolved = match std::fs::canonicalize(path) {
            Ok(resolved) => resolved,
            Err(e) if not_found(&e) => continue,
            Err(e) => {
                tracing::warn!("Unreadable component path {}: {e}", path.display());
                entries.push(sentinel(path, UNREADABLE));
                continue;
            }
        };
        if !resolved.starts_with(&resolved_root) {
            tracing::warn!("Ignoring plugin component outside plugin root: {}", path.display());
            entries.push(sentinel(path, UNREADABLE));
            continue;
        }
        let meta = match std::fs::symlink_metadata(path) {
            Ok(meta) => meta,
            Err(e) if not_found(&e) => continue,
            Err(e) => {
                tracing::warn!("Unreadable component path {}: {e}", path.display());
                entries.push(sentinel(path, UNREADABLE));
                continue;
            }
        };
        if !meta.is_dir() {
            entries.push(stat_of(path, &meta));
            continue;
        }
        let mut stack = vec![path.clone()];
        while let Some(current) = stack.pop() {
            let current_meta = std::fs::symlink_metadata(&current);
            let resolved = std::fs::canonicalize(&current);
            let (current_meta, resolved) = match (current_meta, resolved) {
                (Ok(m), Ok(r)) => (m, r),
                (Err(e), _) | (_, Err(e)) if not_found(&e) => continue,
                (Err(e), _) | (_, Err(e)) => {
                    tracing::warn!("Unreadable component path {}: {e}", current.display());
                    entries.push(sentinel(&current, UNREADABLE));
                    continue;
                }
            };
            if current_meta.file_type().is_symlink() {
                entries.push(stat_of(&current, &current_meta));
                continue;
            }
            if !resolved.starts_with(&resolved_root) {
                tracing::warn!(
                    "Ignoring plugin component outside plugin root: {}",
                    current.display()
                );
                entries.push(sentinel(&current, UNREADABLE));
                continue;
            }
            let reader = match std::fs::read_dir(&current) {
                Ok(reader) => reader,
                Err(e) if not_found(&e) => continue,
                Err(e) => {
                    tracing::warn!("Unreadable component path {}: {e}", current.display());
                    entries.push(sentinel(&current, UNREADABLE));
                    continue;
                }
            };
            let mut children: Vec<(String, PathBuf, std::fs::Metadata)> = Vec::new();
            for child in reader.flatten() {
                let target = child.path();
                if !consume(&target, &mut entries) {
                    break 'paths;
                }
                match std::fs::symlink_metadata(&target) {
                    Ok(meta) => {
                        children.push((
                            child.file_name().to_string_lossy().into_owned(),
                            target,
                            meta,
                        ));
                    }
                    Err(e) if not_found(&e) => {}
                    Err(e) => {
                        tracing::warn!("Unreadable component path {}: {e}", target.display());
                        entries.push(sentinel(&target, UNREADABLE));
                    }
                }
            }
            children.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mut directories = Vec::new();
            for (_, target, meta) in children {
                if meta.is_dir() {
                    directories.push(target);
                } else {
                    entries.push(stat_of(&target, &meta));
                }
            }
            stack.extend(directories.into_iter().rev());
        }
    }
    entries
}

/// Python's `_fingerprint_plugins`.
pub fn fingerprint_plugins(plugins: &[PluginInstance]) -> PluginFingerprints {
    plugins
        .iter()
        .map(|plugin| {
            let paths: Vec<PathBuf> = plugin
                .inventory
                .skills
                .iter()
                .chain(&plugin.inventory.mcp_files)
                .chain(&plugin.inventory.hook_files)
                .cloned()
                .collect();
            (
                plugin.plugin_id.clone(),
                PluginFingerprint {
                    version: plugin.version.clone(),
                    manifest: plugin.manifest.clone(),
                    components: fingerprint_component_paths(&plugin.root, &paths),
                },
            )
        })
        .collect()
}

/// Python's `_plugin_fingerprint_changed`: changed, or either scan was
/// incomplete.
pub fn plugin_fingerprint_changed(before: &PluginFingerprint, after: &PluginFingerprint) -> bool {
    before != after
        || before.components.iter().any(|e| e.mtime_ns < 0)
        || after.components.iter().any(|e| e.mtime_ns < 0)
}

/// Python's `_plugin_login_labels`: newly added plugins whose MCP servers
/// need sign-in, deduplicated in discovery order.
pub fn plugin_login_labels(plugins: &[PluginInstance], added: &BTreeSet<String>) -> Vec<String> {
    let mut labels: Vec<String> = Vec::new();
    for plugin in plugins {
        if !added.contains(&plugin.plugin_id) {
            continue;
        }
        let entries = crate::skills::plugins::adapters::plugin_mcp_server_entries(plugin);
        if !entries.iter().any(|(_, _, needs_login)| *needs_login) {
            continue;
        }
        let label = plugin
            .manifest
            .as_ref()
            .and_then(|m| m.display_name.clone())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| plugin.name.clone());
        if !labels.contains(&label) {
            labels.push(label);
        }
    }
    labels
}

/// The plugin part of the `/reload` report: the counts line, the
/// add/remove/change counts against `previous`, sign-in hints, warnings
/// and repairs. `skill_names` are the skills discovered after the reload.
pub fn plugin_report(
    result: &PluginDiscoveryResult,
    previous: Option<&PluginFingerprints>,
    current: &PluginFingerprints,
    skill_names: &BTreeSet<String>,
    plugin_mcp_servers: usize,
    separator: &str,
) -> String {
    let s = |n: usize| if n == 1 { "" } else { "s" };
    let plugin_count = result.plugins.len();
    let skill_count = skill_names.iter().filter(|n| n.contains(':')).count();
    let hook_count: usize = result
        .plugins
        .iter()
        .map(|p| crate::skills::plugins::adapters::plugin_hook_event_names(p).len())
        .sum();
    let sep = format!(" {separator} ");
    let mut report = format!(
        "\nPlugins: {plugin_count} plugin{}{sep}{skill_count} skill{}{sep}{plugin_mcp_servers} \
         plugin MCP server{}{sep}{hook_count} hook{}",
        s(plugin_count),
        s(skill_count),
        s(plugin_mcp_servers),
        s(hook_count)
    );
    if let Some(previous) = previous {
        let old_ids: BTreeSet<&String> = previous.keys().collect();
        let new_ids: BTreeSet<&String> = current.keys().collect();
        let added: BTreeSet<String> = new_ids.difference(&old_ids).map(|s| (*s).clone()).collect();
        let removed = old_ids.difference(&new_ids).count();
        let changed = old_ids
            .intersection(&new_ids)
            .filter(|id| match (previous.get(**id), current.get(**id)) {
                (Some(before), Some(after)) => plugin_fingerprint_changed(before, after),
                _ => false,
            })
            .count();
        let parts: Vec<String> =
            [(added.len(), "added"), (removed, "removed"), (changed, "changed")]
                .into_iter()
                .filter(|(count, _)| *count > 0)
                .map(|(count, label)| {
                    format!("{count} {} {label}", if count == 1 { "plugin" } else { "plugins" })
                })
                .collect();
        if parts.is_empty() {
            report.push_str("\nPlugin changes: no changes detected.");
        } else {
            report.push_str(&format!("\nPlugin changes: {}.", parts.join(", ")));
        }
        for label in plugin_login_labels(&result.plugins, &added) {
            report.push_str(&format!("\nSign in to {label} via `/mcp`."));
        }
    }
    if !result.warnings.is_empty() {
        report.push_str(&format!("\n{} plugin warning(s) during load.", result.warnings.len()));
    }
    if !result.broken.is_empty() {
        let count = result.broken.len();
        let noun = if count == 1 { "plugin needs" } else { "plugins need" };
        report.push_str(&format!("\n{count} {noun} repair; reinstall or disable via /plugins."));
    }
    report
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn info(name: &str, transport: &str, status: &str, tools: usize) -> McpServerInfo {
        McpServerInfo {
            name: name.into(),
            transport: transport.into(),
            tools: (0..tools)
                .map(|i| crate::mcp::tools::McpToolInfo {
                    name: format!("t{i}"),
                    description: String::new(),
                    input_schema: None,
                })
                .collect(),
            status: status.into(),
            error: None,
            pending_reconnect: false,
            uses_oauth: false,
            duration_ms: None,
        }
    }

    #[test]
    fn mcp_changes_follow_python() {
        let before = vec![info("a", "stdio", "ok", 1), info("b", "stdio", "error", 0)];
        let after = vec![
            info("a", "http", "ok", 1),
            info("b", "stdio", "ok", 2),
            info("c", "stdio", "ok", 0),
        ];
        assert_eq!(
            format_mcp_server_changes(Some(&before), Some(&after), None, "->"),
            "MCP server changes:\n  - Loaded: c\n  - Recovered: b\n  - Reconfigured: a (stdio -> \
             http)"
        );
        assert_eq!(
            format_mcp_server_changes(Some(&after), Some(&after), None, "->"),
            "MCP server changes: no metadata changes detected."
        );
        assert_eq!(
            format_mcp_server_changes(None, None, Some("boom"), "->"),
            "MCP server changes couldn't be determined (boom); use /mcp to check."
        );
    }

    #[test]
    fn reload_changes_mask_keys() {
        let before = ReloadValues::default();
        let after = ReloadValues {
            openai_api_key: Some("sk".into()),
            shell_allow_list: Some(vec!["ls".into()]),
            ..Default::default()
        };
        assert_eq!(
            format_reload_changes(&before, &after),
            vec!["openai_api_key: unset -> set", "shell_allow_list: None -> ['ls']"]
        );
    }
}
