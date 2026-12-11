//! Plugin manifests, Python's `plugins/manifest.py`.

use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value};

use super::{ComponentInventory, PluginError, PluginManifest, PluginResult};
use crate::env::Env;
use crate::skills::pyjson;
use crate::skills::util::{is_relative_to, path_str, resolve};

const MANIFEST_RELATIVE_PATHS: [&str; 3] =
    ["plugin.json", ".claude-plugin/plugin.json", ".codex-plugin/plugin.json"];
const PATH_COMPONENT_FIELDS: [&str; 3] = ["skills", "mcpServers", "hooks"];
const PYTHON_EXTENSIONS_FIELD: &str = "pythonExtensions";

/// Python's `find_manifest_path`.
pub fn find_manifest_path(root: &Path) -> Option<PathBuf> {
    MANIFEST_RELATIVE_PATHS.iter().map(|rel| root.join(rel)).find(|p| p.is_file())
}

fn valid_name(name: &str, allow_at: bool) -> bool {
    !name.is_empty() && !name.chars().any(char::is_whitespace) && (allow_at || !name.contains('@'))
}

/// Python's `_validate_name`.
///
/// # Errors
///
/// `Invalid plugin name: {name!r}`.
pub fn validate_name(
    name: Option<&Value>,
    fallback: Option<&str>,
    allow_at: bool,
) -> PluginResult<String> {
    if let Some(Value::String(name)) = name
        && valid_name(name, allow_at)
    {
        return Ok(name.clone());
    }
    if let Some(fallback) = fallback.filter(|f| valid_name(f, allow_at)) {
        return Ok(fallback.to_owned());
    }
    let repr = name.map_or_else(|| "None".to_owned(), pyjson::py_repr);
    Err(PluginError::Manifest(format!("Invalid plugin name: {repr}")))
}

fn is_windows_absolute(path: &str) -> bool {
    let bytes = path.as_bytes();
    path.starts_with('/')
        || path.starts_with('\\')
        || (bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic())
}

/// Python's `resolve_relative_path`: `(path, None)` or `(None, reason)`.
pub fn resolve_relative_path(
    declaration: &str,
    plugin_root: &Path,
    require_dot_prefix: bool,
    cwd: &Path,
) -> Result<PathBuf, String> {
    let relative = if let Some(rest) = declaration.strip_prefix("./") {
        rest
    } else if require_dot_prefix {
        return Err("path must start with './' relative to plugin root".into());
    } else {
        declaration
    };
    if relative.is_empty() {
        return Err("path must not be empty".into());
    }
    let path = Path::new(relative);
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err("path must not contain '..'".into());
    }
    if path.is_absolute() || is_windows_absolute(relative) {
        return Err("path must stay within the plugin root".into());
    }
    let root = resolve(plugin_root, cwd);
    let resolved = resolve(&plugin_root.join(path), cwd);
    if !is_relative_to(&resolved, &root) {
        return Err("path escapes plugin root".into());
    }
    Ok(resolved)
}

fn component_paths(
    declaration: &Value,
    root: &Path,
    field: &str,
    warnings: &mut Vec<String>,
    cwd: &Path,
) -> Vec<PathBuf> {
    let raw: Vec<&str> = match declaration {
        Value::String(s) => vec![s.as_str()],
        Value::Array(items) => {
            for item in items.iter().filter(|i| !i.is_string()) {
                warnings.push(format!(
                    "ignoring {field}: expected path string, got {}",
                    pyjson::type_name(item)
                ));
            }
            items.iter().filter_map(Value::as_str).collect()
        }
        _ => {
            warnings.push(format!("ignoring {field}: expected path string or list of strings"));
            return Vec::new();
        }
    };
    raw.into_iter()
        .filter_map(|decl| match resolve_relative_path(decl, root, true, cwd) {
            Ok(path) => Some(path),
            Err(reason) => {
                warnings.push(format!("ignoring {field}: {reason}"));
                None
            }
        })
        .collect()
}

fn inline_mcp(value: Option<&Value>) -> Map<String, Value> {
    match value {
        Some(Value::Object(map)) => map.clone(),
        Some(Value::Array(items)) => {
            let mut merged = Map::new();
            for item in items {
                if let Value::Object(map) = item {
                    merged.extend(map.clone());
                }
            }
            merged
        }
        _ => Map::new(),
    }
}

fn inline_hooks(value: Option<&Value>) -> Map<String, Value> {
    let Some(Value::Object(normalized)) = value else { return Map::new() };
    if normalized.is_empty() {
        return Map::new();
    }
    let mut out = Map::new();
    match normalized.get("hooks") {
        Some(Value::Object(wrapped)) => out.insert("hooks".into(), Value::Object(wrapped.clone())),
        _ => out.insert("hooks".into(), Value::Object(normalized.clone())),
    };
    out
}

/// Python's `is_env_truthy`.
pub fn env_truthy(env: &Env, name: &str) -> bool {
    env.get(name).is_some_and(|raw| {
        matches!(raw.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on")
    })
}

fn python_extensions(
    settings: Option<&Value>,
    root: &Path,
    warnings: &mut Vec<String>,
    env: &Env,
    cwd: &Path,
) -> Vec<PathBuf> {
    if !env_truthy(env, "DEEPAGENTS_CODE_EXPERIMENTAL") {
        return Vec::new();
    }
    let Some(Value::Object(settings)) = settings else { return Vec::new() };
    let Some(declaration) = settings.get(PYTHON_EXTENSIONS_FIELD).filter(|v| !v.is_null()) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for path in component_paths(declaration, root, PYTHON_EXTENSIONS_FIELD, warnings, cwd) {
        if path.extension().and_then(|e| e.to_str()) != Some("py") || !path.is_file() {
            warnings.push(format!(
                "ignoring {PYTHON_EXTENSIONS_FIELD}: {} must be an existing Python file",
                path_str(&path)
            ));
            continue;
        }
        entries.push(path);
    }
    entries
}

/// Python's `load_manifest`: the manifest, its path and warnings, or
/// `None` when the plugin has none.
///
/// # Errors
///
/// A manifest that exists but cannot be used.
pub fn load_manifest(
    root: &Path,
    fallback_name: Option<&str>,
    env: &Env,
    cwd: &Path,
) -> PluginResult<Option<(PluginManifest, PathBuf, Vec<String>)>> {
    let Some(manifest_path) = find_manifest_path(root) else { return Ok(None) };
    let shown = path_str(&manifest_path);
    let text = match std::fs::read(&manifest_path) {
        Ok(bytes) => String::from_utf8(bytes).map_err(|e| {
            PluginError::Manifest(format!(
                "Could not read plugin manifest {shown}: 'utf-8' codec can't decode byte 0x{:02x} \
                 in position {}: invalid start byte",
                e.as_bytes().get(e.utf8_error().valid_up_to()).copied().unwrap_or(0),
                e.utf8_error().valid_up_to()
            ))
        })?,
        Err(e) => {
            return Err(PluginError::Manifest(format!(
                "Could not read plugin manifest {shown}: {}",
                crate::skills::util::py_os_error(&e, &manifest_path)
            )));
        }
    };
    let decoded = pyjson::loads(&text)
        .map_err(|e| PluginError::Manifest(format!("Invalid JSON syntax in {shown}: {e}")))?;
    let Value::Object(raw) = decoded else {
        return Err(PluginError::Manifest(format!(
            "Plugin manifest {shown} must be a JSON object"
        )));
    };
    let mut warnings = Vec::new();
    let name = validate_name(raw.get("name"), fallback_name, true)?;
    let mut paths = Vec::new();
    for field in PATH_COMPONENT_FIELDS {
        let Some(declaration) = raw.get(field).filter(|v| !v.is_null()) else { continue };
        if field != "skills" && declaration.is_object() {
            continue;
        }
        let found = component_paths(declaration, root, field, &mut warnings, cwd);
        if !found.is_empty() {
            paths.push((field.to_owned(), found));
        }
    }
    let version = raw.get("version").and_then(Value::as_str).map(str::to_owned);
    let settings = match raw.get("extensions") {
        Some(Value::Object(ext)) => ext.get("com.langchain.deepagents.code").cloned(),
        other => other.cloned(),
    };
    let mut extensions = python_extensions(settings.as_ref(), root, &mut warnings, env, cwd);
    if !extensions.is_empty() && version.as_deref().is_none_or(str::is_empty) {
        warnings.push(format!(
            "ignoring {PYTHON_EXTENSIONS_FIELD}: Python extensions require a non-empty plugin \
             version"
        ));
        extensions.clear();
    }
    let auto_update = matches!(
        &settings,
        Some(Value::Object(s)) if s.get("autoUpdate") == Some(&Value::Bool(true))
    );
    let manifest = PluginManifest {
        name: Some(name),
        version,
        component_paths: paths,
        inline_mcp: inline_mcp(raw.get("mcpServers")),
        inline_hooks: inline_hooks(raw.get("hooks")),
        python_extensions: extensions,
        display_name: raw.get("displayName").and_then(Value::as_str).map(str::to_owned),
        auto_update,
    };
    Ok(Some((manifest, manifest_path, warnings)))
}

fn existing_component_path(path: &Path, root: &Path, cwd: &Path) -> Option<PathBuf> {
    if !path.exists() {
        return None;
    }
    let resolved = resolve(path, cwd);
    if !is_relative_to(&resolved, &resolve(root, cwd)) {
        tracing::warn!("Ignoring plugin component outside plugin root: {}", path.display());
        return None;
    }
    Some(resolved)
}

fn hooks_document_path(path: &Path, root: &Path, cwd: &Path) -> Option<PathBuf> {
    let target = if path.is_dir() { path.join("hooks.json") } else { path.to_path_buf() };
    existing_component_path(&target, root, cwd)
}

fn dedup(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    for path in paths {
        if !out.contains(&path) {
            out.push(path);
        }
    }
    out
}

/// Python's `build_inventory`.
pub fn build_inventory(
    plugin_root: &Path,
    manifest: Option<&PluginManifest>,
    manifest_warnings: &[String],
    cwd: &Path,
) -> ComponentInventory {
    let root = resolve(plugin_root, cwd);
    let declared = |field: &str| manifest.map_or(&[][..], |m| m.component(field)).to_vec();
    let default_skills: Vec<PathBuf> =
        existing_component_path(&root.join("skills"), &root, cwd).into_iter().collect();
    let has_declared_skills = manifest.is_some_and(|m| !m.component("skills").is_empty());
    let root_skill: Vec<PathBuf> = if !default_skills.is_empty() || has_declared_skills {
        Vec::new()
    } else {
        existing_component_path(&root.join("SKILL.md"), &root, cwd).into_iter().collect()
    };
    let mut skills = default_skills;
    skills.extend(declared("skills"));
    skills.extend(root_skill);
    let mut mcp_files: Vec<PathBuf> =
        existing_component_path(&root.join(".mcp.json"), &root, cwd).into_iter().collect();
    mcp_files.extend(declared("mcpServers"));
    let mut hook_files: Vec<PathBuf> =
        hooks_document_path(&root.join("hooks"), &root, cwd).into_iter().collect();
    for path in declared("hooks") {
        hook_files.extend(hooks_document_path(&path, &root, cwd));
    }
    let unsupported =
        ["agents", "commands"].into_iter().filter(|n| root.join(n).is_dir()).map(str::to_owned);
    ComponentInventory {
        skills: dedup(skills),
        mcp_files: dedup(mcp_files),
        hook_files: dedup(hook_files),
        unsupported: unsupported.collect(),
        warnings: manifest_warnings.to_vec(),
    }
}
