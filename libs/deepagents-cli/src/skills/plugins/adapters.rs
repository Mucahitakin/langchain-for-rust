//! What enabled plugins bring to an agent, Python's `plugins/adapters`
//! (`skills.py`, `mcp.py`, `hooks.py`) and `plugins/substitution.py`.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::discovery::discover_plugins;
use super::{BrokenPluginInstall, PluginContext, PluginInstance};
use crate::skills::util::{path_str, resolve};

fn skill_source_path(path: &Path) -> PathBuf {
    if path.file_name().is_some_and(|n| n == "SKILL.md") {
        path.parent().map(Path::to_path_buf).unwrap_or_default()
    } else {
        path.to_path_buf()
    }
}

/// Python's `plugin_skill_sources`: `(path, "Plugin: {id}", id)` of each
/// existing plugin skill directory.
pub fn plugin_skill_sources(plugins: &[PluginInstance]) -> Vec<(PathBuf, String, String)> {
    let mut sources = Vec::new();
    for plugin in plugins {
        for path in &plugin.inventory.skills {
            let source = skill_source_path(path);
            if source.exists() {
                sources.push((
                    source,
                    format!("Plugin: {}", plugin.plugin_id),
                    plugin.plugin_id.clone(),
                ));
            }
        }
    }
    sources
}

/// Python's `plugin_skill_roots`: the containment roots of plugin skills.
pub fn plugin_skill_roots(plugins: &[PluginInstance]) -> Vec<PathBuf> {
    plugins.iter().flat_map(|p| p.inventory.skills.iter().map(|s| skill_source_path(s))).collect()
}

/// Python's `discover_plugin_skill_state`.
#[derive(Debug, Clone, Default)]
pub struct PluginSkillState {
    /// `(skill directory, plugin id)`, the namespace being the id.
    pub sources: Vec<(PathBuf, String)>,
    /// Roots skill content may be read from.
    pub roots: Vec<PathBuf>,
    /// The plugins loaded.
    pub plugin_ids: Vec<String>,
    /// Enabled plugins whose files are missing.
    pub broken: Vec<BrokenPluginInstall>,
}

/// Python's `discover_plugin_skill_state`.
pub fn discover_plugin_skill_state(ctx: &PluginContext<'_>) -> PluginSkillState {
    let result = discover_plugins(ctx);
    PluginSkillState {
        sources: plugin_skill_sources(&result.plugins)
            .into_iter()
            .map(|(path, _, namespace)| (path, namespace))
            .collect(),
        roots: plugin_skill_roots(&result.plugins),
        plugin_ids: result.plugins.iter().map(|p| p.plugin_id.clone()).collect(),
        broken: result.broken,
    }
}

/// Python's `plugin_environment`.
pub fn plugin_environment(
    plugin_root: &Path,
    plugin_data: &Path,
    project_dir: Option<&Path>,
) -> Vec<(String, String)> {
    let root = path_str(plugin_root);
    let data = path_str(plugin_data);
    let mut env = vec![
        ("CLAUDE_PLUGIN_ROOT".to_owned(), root.clone()),
        ("CLAUDE_PLUGIN_DATA".to_owned(), data.clone()),
        ("PLUGIN_ROOT".to_owned(), root),
        ("PLUGIN_DATA".to_owned(), data),
    ];
    if let Some(project) = project_dir {
        env.push(("CLAUDE_PROJECT_DIR".to_owned(), path_str(project)));
    }
    env
}

/// Python's `substitute_json`: `${CLAUDE_PLUGIN_ROOT}` and friends replaced
/// in every string.
pub fn substitute_json(value: &Value, env: &[(String, String)]) -> Value {
    match value {
        Value::String(s) => {
            let mut out = s.clone();
            for (key, replacement) in env {
                out = out.replace(&format!("${{{key}}}"), replacement);
            }
            Value::String(out)
        }
        Value::Array(items) => {
            Value::Array(items.iter().map(|i| substitute_json(i, env)).collect())
        }
        Value::Object(map) => {
            Value::Object(map.iter().map(|(k, v)| (k.clone(), substitute_json(v, env))).collect())
        }
        other => other.clone(),
    }
}

fn safe_mcp_name_part(value: &str) -> String {
    let mut sanitized = String::new();
    let mut in_bad = false;
    for c in value.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            sanitized.push(c);
            in_bad = false;
        } else if !in_bad {
            sanitized.push('_');
            in_bad = true;
        }
    }
    let sanitized = sanitized.trim_matches('_').to_owned();
    if sanitized == value && !sanitized.is_empty() && sanitized.chars().count() <= 48 {
        return sanitized;
    }
    let digest: String =
        Sha256::digest(value.as_bytes()).iter().take(4).map(|b| format!("{b:02x}")).collect();
    let prefix: String = sanitized.chars().take(48).collect();
    let prefix = if prefix.is_empty() { "unnamed".to_owned() } else { prefix };
    format!("{prefix}_{digest}")
}

/// Python's `scoped_mcp_server_name`.
pub fn scoped_mcp_server_name(plugin_id: &str, server_name: &str) -> String {
    format!("plugin__{}__{}", safe_mcp_name_part(plugin_id), safe_mcp_name_part(server_name))
}

fn server_map(raw: &Value) -> Map<String, Value> {
    let Value::Object(map) = raw else { return Map::new() };
    if let Some(Value::Object(wrapped)) = map.get("mcpServers") {
        return wrapped.clone();
    }
    if let Some(Value::Object(wrapped)) = map.get("mcp_servers") {
        return wrapped.clone();
    }
    map.clone()
}

fn load_mcp_server_map(path: &Path) -> Map<String, Value> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => {
            tracing::warn!(
                "Skipping plugin MCP config {}: {}",
                path_str(path),
                crate::skills::util::py_os_error(&e, path)
            );
            return Map::new();
        }
    };
    match crate::skills::pyjson::loads(&text) {
        Ok(raw) => server_map(&raw),
        Err(e) => {
            tracing::warn!("Skipping plugin MCP config {}: {e}", path_str(path));
            Map::new()
        }
    }
}

fn is_bundle(path: &Path) -> bool {
    matches!(path.extension().and_then(|e| e.to_str()), Some("mcpb" | "dxt"))
}

/// The plugin's declared MCP servers, unscoped.
pub fn plugin_mcp_server_map(plugin: &PluginInstance) -> Map<String, Value> {
    let mut servers = Map::new();
    for path in &plugin.inventory.mcp_files {
        if is_bundle(path) {
            tracing::warn!(
                "Skipping unsupported MCP bundle for plugin {}: {}",
                plugin.plugin_id,
                path_str(path)
            );
            continue;
        }
        servers.extend(load_mcp_server_map(path));
    }
    if let Some(manifest) = &plugin.manifest
        && !manifest.inline_mcp.is_empty()
    {
        servers.extend(server_map(&Value::Object(manifest.inline_mcp.clone())));
    }
    servers
}

/// Python's `plugin_mcp_server_entries`: `(label, scoped name, needs login)`.
pub fn plugin_mcp_server_entries(plugin: &PluginInstance) -> Vec<(String, String, bool)> {
    plugin_mcp_server_map(plugin)
        .iter()
        .map(|(name, server)| {
            let needs_login = match server {
                Value::Object(s) => {
                    matches!(s.get("type").and_then(Value::as_str), Some("http" | "sse"))
                        || s.get("url").is_some_and(Value::is_string)
                }
                _ => false,
            };
            (name.clone(), scoped_mcp_server_name(&plugin.plugin_id, name), needs_login)
        })
        .collect()
}

/// Python's `plugin_mcp_server_names`.
pub fn plugin_mcp_server_names(plugin: &PluginInstance) -> Vec<String> {
    plugin_mcp_server_map(plugin)
        .keys()
        .map(|name| scoped_mcp_server_name(&plugin.plugin_id, name))
        .collect()
}

fn normalize_server(
    server: &Value,
    plugin: &PluginInstance,
    project_dir: Option<&Path>,
    cwd: &Path,
) -> Value {
    let env = plugin_environment(&plugin.root, &plugin.data_dir, project_dir);
    let mut substituted = substitute_json(server, &env);
    if let Value::Object(map) = &mut substituted {
        if let Some(Value::String(dir)) = map.get("cwd")
            && !dir.is_empty()
            && !Path::new(dir).is_absolute()
        {
            let resolved = path_str(&resolve(&plugin.root.join(dir), cwd));
            map.insert("cwd".into(), Value::String(resolved));
        }
        let mut merged: Map<String, Value> =
            env.into_iter().map(|(k, v)| (k, Value::String(v))).collect();
        if let Some(Value::Object(own)) = map.get("env") {
            merged.extend(own.clone());
        }
        map.insert("env".into(), Value::Object(merged));
    }
    substituted
}

/// Python's `plugin_mcp_configs`: one `{"mcpServers": {...}}` layer per
/// plugin, server names scoped, `.mcp.json` before manifest servers.
pub fn plugin_mcp_configs(
    plugins: &[PluginInstance],
    project_dir: Option<&Path>,
    cwd: &Path,
) -> Vec<Map<String, Value>> {
    let mut configs = Vec::new();
    for plugin in plugins {
        if let Err(e) = std::fs::create_dir_all(&plugin.data_dir) {
            tracing::warn!(
                "Could not create plugin data dir for {}: {}: {e}",
                plugin.plugin_id,
                path_str(&plugin.data_dir)
            );
        }
        let mut scoped = Map::new();
        for (name, server) in plugin_mcp_server_map(plugin) {
            scoped.insert(
                scoped_mcp_server_name(&plugin.plugin_id, &name),
                normalize_server(&server, plugin, project_dir, cwd),
            );
        }
        if !scoped.is_empty() {
            let mut layer = Map::new();
            layer.insert("mcpServers".into(), Value::Object(scoped));
            configs.push(layer);
        }
    }
    configs
}

/// Python's `discover_plugin_mcp_configs`.
pub fn discover_plugin_mcp_configs(
    ctx: &PluginContext<'_>,
    project_dir: Option<&Path>,
) -> Vec<Map<String, Value>> {
    let result = discover_plugins(ctx);
    for warning in &result.warnings {
        tracing::warn!("Plugin discovery warning while loading MCP: {warning}");
    }
    plugin_mcp_configs(&result.plugins, project_dir, ctx.cwd)
}

/// A plugin hooks document with where it came from and the environment its
/// commands get, Python's `(PluginHooksSource, document)`.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginHooksDocument {
    /// The `hooks.json` (or manifest) path.
    pub location: String,
    /// The plugin.
    pub plugin_id: String,
    /// `CLAUDE_PLUGIN_ROOT` and friends.
    pub env: Vec<(String, String)>,
    /// The decoded document.
    pub document: Value,
}

/// Python's `discover_plugin_hook_sources` without the hooks runtime:
/// the documents and warning messages.
pub fn plugin_hook_documents(
    plugins: &[PluginInstance],
    project_dir: Option<&Path>,
) -> (Vec<PluginHooksDocument>, Vec<String>) {
    let mut documents = Vec::new();
    let mut diagnostics = Vec::new();
    for plugin in plugins {
        let mut found: Vec<(String, Value)> = Vec::new();
        for path in &plugin.inventory.hook_files {
            match std::fs::read_to_string(path)
                .map_err(|e| crate::skills::util::py_os_error(&e, path))
                .and_then(|t| crate::skills::pyjson::loads(&t))
            {
                Ok(document) => found.push((path_str(path), document)),
                Err(e) => diagnostics.push(format!("Could not read {}: {e}", path_str(path))),
            }
        }
        if let Some(manifest) = &plugin.manifest
            && !manifest.inline_hooks.is_empty()
        {
            let location = super::manifest::find_manifest_path(&plugin.root)
                .unwrap_or_else(|| plugin.root.clone());
            found.push((path_str(&location), Value::Object(manifest.inline_hooks.clone())));
        }
        if found.is_empty() {
            continue;
        }
        if let Err(e) = std::fs::create_dir_all(&plugin.data_dir) {
            diagnostics.push(format!(
                "Could not create the data directory for plugin {}: {}",
                plugin.plugin_id,
                crate::skills::util::py_os_error(&e, &plugin.data_dir)
            ));
        }
        let env = plugin_environment(&plugin.root, &plugin.data_dir, project_dir);
        for (location, document) in found {
            documents.push(PluginHooksDocument {
                location,
                plugin_id: plugin.plugin_id.clone(),
                env: env.clone(),
                document,
            });
        }
    }
    (documents, diagnostics)
}

/// Python's `plugin_hook_event_names`: the Hooks v2 events a plugin's hook
/// files and inline hooks declare, in declaration order, deduplicated.
pub fn plugin_hook_event_names(plugin: &PluginInstance) -> Vec<String> {
    let mut documents: Vec<Value> = Vec::new();
    for path in &plugin.inventory.hook_files {
        let (decoded, document, _, _) = crate::hooks::config::read_hooks_json(path);
        if decoded {
            documents.push(document);
        }
    }
    if let Some(manifest) = &plugin.manifest
        && !manifest.inline_hooks.is_empty()
    {
        documents.push(Value::Object(manifest.inline_hooks.clone()));
    }
    let mut events: Vec<String> = Vec::new();
    for document in &documents {
        let Some(hooks) = document.get("hooks").and_then(Value::as_object) else { continue };
        for name in hooks.keys() {
            if crate::hooks::models::HookEvent::parse(name).is_some() && !events.contains(name) {
                events.push(name.clone());
            }
        }
    }
    events
}
