//! Plugin state, Python's `plugins/store.py`: the marketplace, enablement,
//! install and update files under `<profile>/.state`, the plugin storage
//! root (`<profile>/plugins` or `DEEPAGENTS_CODE_PLUGIN_CACHE_DIR`), and
//! the cross-process mutation lock.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::{
    InstalledPluginEntry, MARKETPLACE_SOURCE_TYPES, MarketplaceRecord, PluginContext, PluginError,
    PluginResult, split_plugin_id,
};
use crate::skills::pyjson;
use crate::skills::util::{expanduser, path_str, resolve};

const STORAGE_VERSION: i64 = 1;
const INSTALLED_STORAGE_VERSION: i64 = 2;
const CACHE_SLUG_LENGTH: usize = 48;
const CACHE_DIGEST_LENGTH: usize = 32;

/// The default marketplace.
pub const DEFAULT_MARKETPLACE: &str = "langchain-plugins";
/// Its GitHub repository.
pub const DEFAULT_MARKETPLACE_SOURCE: &str = "langchain-ai/langchain-plugins";

/// Python's `plugin_storage_root`.
pub fn plugin_storage_root(ctx: &PluginContext<'_>) -> PathBuf {
    match ctx.env.get("DEEPAGENTS_CODE_PLUGIN_CACHE_DIR").filter(|v| !v.is_empty()) {
        Some(raw) => expanduser(raw, ctx.env),
        None => ctx.paths.root.join("plugins"),
    }
}

/// Python's `sanitize_plugin_id`.
pub fn sanitize_plugin_id(value: &str) -> String {
    let slug: String = value
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '-' })
        .collect();
    let slug: String = slug.trim_matches('-').chars().take(CACHE_SLUG_LENGTH).collect();
    let slug = if slug.is_empty() { "plugin".to_owned() } else { slug };
    let digest = opaque_cache_key(value);
    format!("{slug}-{}", &digest[..CACHE_DIGEST_LENGTH])
}

/// Python's `opaque_cache_key`: the SHA-256 hex digest.
pub fn opaque_cache_key(value: &str) -> String {
    Sha256::digest(value.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// Python's `plugin_data_dir`.
pub fn plugin_data_dir(ctx: &PluginContext<'_>, plugin_id: &str) -> PathBuf {
    plugin_storage_root(ctx).join("data").join(sanitize_plugin_id(plugin_id))
}

/// Python's `ensure_plugin_data_dir`.
///
/// # Errors
///
/// When it cannot be created.
pub fn ensure_plugin_data_dir(ctx: &PluginContext<'_>, plugin_id: &str) -> PluginResult<PathBuf> {
    let dir = plugin_data_dir(ctx, plugin_id);
    std::fs::create_dir_all(&dir).map_err(|e| os_error(&e, &dir))?;
    Ok(dir)
}

/// Python's `ensure_marketplace_cache_dir`.
///
/// # Errors
///
/// When it cannot be created.
pub fn ensure_marketplace_cache_dir(ctx: &PluginContext<'_>) -> PluginResult<PathBuf> {
    let dir = plugin_storage_root(ctx).join("marketplaces");
    std::fs::create_dir_all(&dir).map_err(|e| os_error(&e, &dir))?;
    Ok(dir)
}

/// Python's `versioned_cache_path`.
///
/// # Errors
///
/// When the id is invalid or the cache cannot be created.
pub fn versioned_cache_path(
    ctx: &PluginContext<'_>,
    plugin_id: &str,
    version: Option<&str>,
) -> PluginResult<PathBuf> {
    let (plugin, marketplace) = split_plugin_id(plugin_id)?;
    let root = plugin_storage_root(ctx).join("cache");
    std::fs::create_dir_all(&root).map_err(|e| os_error(&e, &root))?;
    Ok(root
        .join(sanitize_plugin_id(&marketplace))
        .join(sanitize_plugin_id(&plugin))
        .join(sanitize_plugin_id(version.unwrap_or("unversioned"))))
}

/// An `OSError` for `path`.
pub fn os_error(error: &std::io::Error, path: &Path) -> PluginError {
    let message = crate::skills::util::py_os_error(error, path);
    if error.kind() == std::io::ErrorKind::NotFound {
        PluginError::NotFound(message)
    } else {
        PluginError::Os(message)
    }
}

fn state_file(ctx: &PluginContext<'_>, name: &str) -> PathBuf {
    ctx.paths.state_dir().join(name)
}

fn invalid_state(path: &Path, detail: &str, strict: bool) -> PluginResult<Map<String, Value>> {
    let message = format!("Plugin state file {} {detail}", path_str(path));
    if strict {
        return Err(PluginError::State(message));
    }
    tracing::warn!("{message}");
    Ok(Map::new())
}

/// Python's `_load_json`.
fn load_json(path: &Path, max_version: i64, strict: bool) -> PluginResult<Map<String, Value>> {
    if !path.exists() {
        return Ok(Map::new());
    }
    let text = match std::fs::read(path) {
        Ok(bytes) => match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(e) => {
                let at = e.utf8_error().valid_up_to();
                let byte = e.as_bytes().get(at).copied().unwrap_or(0);
                return invalid_state(
                    path,
                    &format!(
                        "could not be read: 'utf-8' codec can't decode byte 0x{byte:02x} in \
                         position {at}: invalid start byte"
                    ),
                    strict,
                );
            }
        },
        Err(e) => {
            return invalid_state(
                path,
                &format!("could not be read: {}", crate::skills::util::py_os_error(&e, path)),
                strict,
            );
        }
    };
    let data = match pyjson::loads(&text) {
        Ok(data) => data,
        Err(message) => {
            return invalid_state(path, &format!("could not be read: {message}"), strict);
        }
    };
    let Value::Object(map) = data else {
        return invalid_state(path, "is not a JSON object", strict);
    };
    if let Some(version) = map.get("version").filter(|v| !v.is_null()) {
        let ok = version.as_i64().is_some_and(|v| v <= max_version) && !version.is_boolean();
        if !ok {
            return invalid_state(
                path,
                &format!("has unsupported version {}", pyjson::py_repr(version)),
                strict,
            );
        }
    }
    Ok(map)
}

fn shape_error(path: &Path, detail: &str) -> PluginError {
    PluginError::State(format!("Plugin state file {} {detail}", path_str(path)))
}

/// Python's `_atomic_write_json`: sorted keys, indent 2, a final newline.
fn write_json(path: &Path, data: Value) -> PluginResult<()> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let text = format!("{}\n", pyjson::dumps(&data, 2, true));
    crate::skills::util::atomic_write(path, &format!(".{name}."), &text)
        .map_err(|e| os_error(&e, path))
}

/// Python's `load_marketplace_records`, the default marketplace included
/// unless removed.
///
/// # Errors
///
/// With `strict`, an unreadable or malformed file.
pub fn load_marketplace_records(
    ctx: &PluginContext<'_>,
    strict: bool,
) -> PluginResult<BTreeMap<String, MarketplaceRecord>> {
    let path = state_file(ctx, "plugin_marketplaces.json");
    let data = load_json(&path, STORAGE_VERSION, strict)?;
    let raw = match data.get("marketplaces") {
        None => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(_) => {
            if strict {
                return Err(shape_error(&path, "has invalid marketplaces data"));
            }
            return Ok(BTreeMap::new());
        }
    };
    // Python keeps insertion order: the default first, then the file's
    // (sorted) order. Callers that list records sort them or rely on that.
    let mut records = BTreeMap::new();
    if !raw.contains_key(DEFAULT_MARKETPLACE) {
        let location = plugin_storage_root(ctx).join("marketplaces").join(format!(
            "repository-{}",
            opaque_cache_key(&format!("marketplace-github-{DEFAULT_MARKETPLACE_SOURCE}"))
        ));
        records.insert(
            DEFAULT_MARKETPLACE.to_owned(),
            MarketplaceRecord {
                name: DEFAULT_MARKETPLACE.into(),
                source_type: "github".into(),
                source: DEFAULT_MARKETPLACE_SOURCE.into(),
                install_location: path_str(&location),
                git_ref: None,
            },
        );
    }
    for (name, record) in &raw {
        let Value::Object(record) = record else { continue };
        let source_type = record.get("source_type").and_then(Value::as_str);
        let source = record.get("source").and_then(Value::as_str);
        let location = match record.get("install_location") {
            None => source.map(str::to_owned),
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => None,
        };
        let (Some(source_type), Some(source), Some(location)) = (source_type, source, location)
        else {
            tracing::debug!(
                "Skipping unsupported marketplace record {}",
                crate::paths::py_repr(name)
            );
            continue;
        };
        if !MARKETPLACE_SOURCE_TYPES.contains(&source_type) {
            continue;
        }
        records.insert(
            name.clone(),
            MarketplaceRecord {
                name: name.clone(),
                source_type: source_type.to_owned(),
                source: source.to_owned(),
                install_location: location,
                git_ref: record.get("ref").and_then(Value::as_str).map(str::to_owned),
            },
        );
    }
    Ok(records)
}

/// The records in Python's dict order: the default (when not in the file)
/// first, then the file's names sorted.
pub fn marketplace_records_in_order(
    ctx: &PluginContext<'_>,
) -> PluginResult<Vec<MarketplaceRecord>> {
    let path = state_file(ctx, "plugin_marketplaces.json");
    let raw_has_default = load_json(&path, STORAGE_VERSION, false)?
        .get("marketplaces")
        .and_then(Value::as_object)
        .is_some_and(|m| m.contains_key(DEFAULT_MARKETPLACE));
    let file_order: Vec<String> = load_json(&path, STORAGE_VERSION, false)?
        .get("marketplaces")
        .and_then(Value::as_object)
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    let mut records = load_marketplace_records(ctx, false)?;
    let mut out = Vec::new();
    if !raw_has_default && let Some(default) = records.remove(DEFAULT_MARKETPLACE) {
        out.push(default);
    }
    for name in file_order {
        if let Some(record) = records.remove(&name) {
            out.push(record);
        }
    }
    Ok(out)
}

fn raw_marketplaces(ctx: &PluginContext<'_>) -> PluginResult<(PathBuf, Map<String, Value>)> {
    let path = state_file(ctx, "plugin_marketplaces.json");
    let data = load_json(&path, STORAGE_VERSION, true)?;
    let marketplaces = match data.get("marketplaces") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(_) => return Err(shape_error(&path, "has invalid marketplaces data")),
    };
    Ok((path, marketplaces))
}

/// Python's `save_marketplace_record`.
///
/// # Errors
///
/// When the file is malformed or cannot be written.
pub fn save_marketplace_record(
    ctx: &PluginContext<'_>,
    record: &MarketplaceRecord,
) -> PluginResult<()> {
    let (path, mut marketplaces) = raw_marketplaces(ctx)?;
    let mut entry = json!({
        "install_location": record.install_location,
        "source_type": record.source_type,
        "source": record.source,
    });
    if let Some(git_ref) = record.git_ref.as_ref().filter(|r| !r.is_empty()) {
        entry["ref"] = Value::String(git_ref.clone());
    }
    marketplaces.insert(record.name.clone(), entry);
    write_json(&path, json!({"version": STORAGE_VERSION, "marketplaces": marketplaces}))
}

/// Python's `remove_marketplace_record`.
///
/// # Errors
///
/// When the file is malformed or cannot be written.
pub fn remove_marketplace_record(ctx: &PluginContext<'_>, name: &str) -> PluginResult<bool> {
    let (path, mut marketplaces) = raw_marketplaces(ctx)?;
    if !load_marketplace_records(ctx, true)?.contains_key(name) {
        return Ok(false);
    }
    marketplaces.shift_remove(name);
    if name == DEFAULT_MARKETPLACE {
        marketplaces.insert(name.to_owned(), Value::Null);
    }
    write_json(&path, json!({"version": STORAGE_VERSION, "marketplaces": marketplaces}))?;
    Ok(true)
}

/// Python's `load_enabled_plugin_ids`.
///
/// # Errors
///
/// With `strict`, an unreadable or malformed file.
pub fn load_enabled_plugin_ids(
    ctx: &PluginContext<'_>,
    strict: bool,
) -> PluginResult<std::collections::BTreeSet<String>> {
    let path = state_file(ctx, "plugin_state.json");
    let data = load_json(&path, STORAGE_VERSION, strict)?;
    let enabled = match data.get("enabledPlugins") {
        None => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(_) => {
            if strict {
                return Err(shape_error(&path, "has invalid enabledPlugins data"));
            }
            return Ok(Default::default());
        }
    };
    if strict && enabled.values().any(|v| !v.is_boolean()) {
        return Err(shape_error(&path, "has malformed enabledPlugins entries"));
    }
    Ok(enabled.into_iter().filter(|(_, v)| *v == Value::Bool(true)).map(|(k, _)| k).collect())
}

/// Python's `set_plugin_enabled`.
///
/// # Errors
///
/// When the file is malformed or cannot be written.
pub fn set_plugin_enabled(
    ctx: &PluginContext<'_>,
    plugin_id: &str,
    enabled: bool,
) -> PluginResult<()> {
    let mut ids = load_enabled_plugin_ids(ctx, true)?;
    if enabled {
        ids.insert(plugin_id.to_owned());
    } else {
        ids.remove(plugin_id);
    }
    let map: Map<String, Value> = ids.into_iter().map(|id| (id, Value::Bool(true))).collect();
    write_json(
        &state_file(ctx, "plugin_state.json"),
        json!({"version": STORAGE_VERSION, "enabledPlugins": map}),
    )
}

/// Python's `load_available_plugin_updates`.
pub fn load_available_plugin_updates(ctx: &PluginContext<'_>) -> BTreeMap<String, String> {
    let data = load_json(&state_file(ctx, "plugin_updates.json"), STORAGE_VERSION, false)
        .unwrap_or_default();
    match data.get("available") {
        Some(Value::Object(map)) => {
            map.iter().filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_owned()))).collect()
        }
        _ => BTreeMap::new(),
    }
}

/// Python's `save_available_plugin_updates`.
///
/// # Errors
///
/// When the file cannot be written.
pub fn save_available_plugin_updates(
    ctx: &PluginContext<'_>,
    available: &BTreeMap<String, String>,
) -> PluginResult<()> {
    write_json(
        &state_file(ctx, "plugin_updates.json"),
        json!({"version": STORAGE_VERSION, "available": available}),
    )
}

fn parse_installed_entry(value: &Value) -> Option<InstalledPluginEntry> {
    let Value::Object(entry) = value else { return None };
    let truthy = |v: &&Value| match v {
        Value::Null | Value::Bool(false) => false,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::Bool(true) => true,
    };
    let install_path =
        entry.get("installPath").filter(truthy).or_else(|| entry.get("install_path"));
    let install_path = install_path.and_then(Value::as_str).filter(|p| !p.is_empty())?;
    let version = match entry.get("version") {
        None | Some(Value::Null) => None,
        Some(Value::String(v)) if !v.is_empty() => Some(v.clone()),
        Some(_) => return None,
    };
    Some(InstalledPluginEntry { install_path: install_path.to_owned(), version })
}

/// Python's `load_installed_plugins`.
///
/// # Errors
///
/// With `strict`, an unreadable or malformed file.
pub fn load_installed_plugins(
    ctx: &PluginContext<'_>,
    strict: bool,
) -> PluginResult<BTreeMap<String, InstalledPluginEntry>> {
    let path = state_file(ctx, "installed_plugins.json");
    let data = load_json(&path, INSTALLED_STORAGE_VERSION, strict)?;
    let raw = match data.get("plugins") {
        None => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(_) => {
            if strict {
                return Err(shape_error(&path, "has invalid plugins data"));
            }
            return Ok(BTreeMap::new());
        }
    };
    let mut result = BTreeMap::new();
    for (plugin_id, entries) in &raw {
        let Value::Array(entries) = entries else {
            if strict {
                return Err(shape_error(&path, "has malformed plugin entries"));
            }
            continue;
        };
        match entries.iter().find_map(parse_installed_entry) {
            Some(entry) => {
                result.insert(plugin_id.clone(), entry);
            }
            None if strict => {
                return Err(shape_error(
                    &path,
                    &format!("has malformed entry for {}", crate::paths::py_repr(plugin_id)),
                ));
            }
            None => {}
        }
    }
    Ok(result)
}

fn write_installed_plugins(
    ctx: &PluginContext<'_>,
    plugins: &BTreeMap<String, InstalledPluginEntry>,
) -> PluginResult<()> {
    let mut map = Map::new();
    for (id, entry) in plugins {
        let mut payload = json!({"installPath": entry.install_path});
        if let Some(version) = &entry.version {
            payload["version"] = Value::String(version.clone());
        }
        map.insert(id.clone(), Value::Array(vec![payload]));
    }
    write_json(
        &state_file(ctx, "installed_plugins.json"),
        json!({"version": INSTALLED_STORAGE_VERSION, "plugins": map}),
    )
}

/// Python's `add_installed_plugin`.
///
/// # Errors
///
/// When the file is malformed or cannot be written.
pub fn add_installed_plugin(
    ctx: &PluginContext<'_>,
    plugin_id: &str,
    install_path: &str,
    version: Option<&str>,
) -> PluginResult<()> {
    let mut plugins = load_installed_plugins(ctx, true)?;
    plugins.insert(
        plugin_id.to_owned(),
        InstalledPluginEntry {
            install_path: install_path.to_owned(),
            version: version.map(str::to_owned),
        },
    );
    write_installed_plugins(ctx, &plugins)
}

/// Python's `install_path_exists`.
pub fn install_path_exists(install_path: &str) -> bool {
    Path::new(install_path).is_dir()
}

/// Python's `remove_installed_plugin`.
///
/// # Errors
///
/// When the file is malformed or cannot be written.
pub fn remove_installed_plugin(
    ctx: &PluginContext<'_>,
    plugin_id: &str,
) -> PluginResult<Option<InstalledPluginEntry>> {
    let mut plugins = load_installed_plugins(ctx, true)?;
    let removed = plugins.remove(plugin_id);
    write_installed_plugins(ctx, &plugins)?;
    Ok(removed)
}

/// `shutil.copytree(source, target, symlinks=True)`.
pub fn copy_tree(source: &Path, target: &Path) -> std::io::Result<()> {
    std::fs::create_dir(target)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let from = entry.path();
        let to = target.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            let link = std::fs::read_link(&from)?;
            #[cfg(unix)]
            std::os::unix::fs::symlink(&link, &to)?;
            #[cfg(windows)]
            {
                if from.is_dir() {
                    std::os::windows::fs::symlink_dir(&link, &to)?;
                } else {
                    std::os::windows::fs::symlink_file(&link, &to)?;
                }
            }
        } else if kind.is_dir() {
            copy_tree(&from, &to)?;
        } else {
            std::fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

/// Python's `cache_and_register_plugin`.
///
/// # Errors
///
/// A missing source, a failed copy or validation, or the install file.
pub fn cache_and_register_plugin(
    ctx: &PluginContext<'_>,
    plugin_id: &str,
    source_dir: &Path,
    version: Option<&str>,
    validate: &dyn Fn(&Path) -> PluginResult<()>,
    refresh: bool,
) -> PluginResult<PathBuf> {
    let source = resolve(source_dir, ctx.cwd);
    if !source.is_dir() {
        return Err(PluginError::NotFound(format!(
            "Plugin source directory not found: {}",
            path_str(&source)
        )));
    }
    let cache_path = versioned_cache_path(ctx, plugin_id, version)?;
    if !refresh
        && cache_path.exists()
        && version.is_some()
        && std::fs::read_dir(&cache_path).is_ok_and(|mut d| d.next().is_some())
    {
        validate(&cache_path)?;
        add_installed_plugin(ctx, plugin_id, &path_str(&cache_path), version)?;
        return Ok(cache_path);
    }
    let parent = cache_path.parent().map(Path::to_path_buf).unwrap_or_default();
    std::fs::create_dir_all(&parent).map_err(|e| os_error(&e, &parent))?;
    let name = cache_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let pid = std::process::id();
    let temp = parent.join(format!(".{name}.tmp-{pid}"));
    let backup = parent.join(format!(".{name}.backup-{pid}"));
    let _ = std::fs::remove_dir_all(&temp);
    let _ = std::fs::remove_dir_all(&backup);
    let result = (|| -> PluginResult<()> {
        copy_tree(&source, &temp).map_err(|e| os_error(&e, &source))?;
        let git = temp.join(".git");
        if git.exists() {
            let _ = std::fs::remove_dir_all(&git);
        }
        validate(&temp)?;
        if cache_path.exists() {
            std::fs::rename(&cache_path, &backup).map_err(|e| os_error(&e, &cache_path))?;
        }
        if let Err(e) = std::fs::rename(&temp, &cache_path) {
            if backup.exists() && !cache_path.exists() {
                let _ = std::fs::rename(&backup, &cache_path);
            }
            return Err(os_error(&e, &temp));
        }
        let _ = std::fs::remove_dir_all(&backup);
        Ok(())
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_dir_all(&temp);
        return Err(error);
    }
    let resolved = resolve(&cache_path, ctx.cwd);
    add_installed_plugin(ctx, plugin_id, &path_str(&resolved), version)?;
    Ok(resolved)
}

/// Python's `store.uninstall_plugin`.
///
/// # Errors
///
/// When a state file is malformed or cannot be written.
pub fn uninstall_plugin_record(ctx: &PluginContext<'_>, plugin_id: &str) -> PluginResult<()> {
    load_installed_plugins(ctx, true)?;
    load_enabled_plugin_ids(ctx, true)?;
    let removed = remove_installed_plugin(ctx, plugin_id)?;
    set_plugin_enabled(ctx, plugin_id, false)?;
    if let Some(removed) = removed {
        let path = Path::new(&removed.install_path);
        if path.is_dir() {
            let _ = std::fs::remove_dir_all(path);
        }
    }
    Ok(())
}

thread_local! {
    static HELD: RefCell<Vec<PathBuf>> = const { RefCell::new(Vec::new()) };
}

/// The plugin mutation lock, Python's `plugin_mutation_lock`: a file lock
/// on `<storage root>/.mutation.lock`, reentrant within a thread.
pub struct MutationLock {
    path: PathBuf,
    file: Option<std::fs::File>,
}

impl MutationLock {
    /// Takes the lock: waits for it, or with `wait == false` fails at once
    /// when another process holds it.
    ///
    /// # Errors
    ///
    /// [`PluginError::Timeout`], or the lock file cannot be created.
    pub fn acquire(ctx: &PluginContext<'_>, wait: bool) -> PluginResult<Self> {
        let root = plugin_storage_root(ctx);
        std::fs::create_dir_all(&root).map_err(|e| os_error(&e, &root))?;
        let path = root.join(".mutation.lock");
        let held = HELD.with(|h| h.borrow().iter().any(|p| p == &path));
        if held {
            HELD.with(|h| h.borrow_mut().push(path.clone()));
            return Ok(Self { path, file: None });
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .map_err(|e| os_error(&e, &path))?;
        if wait {
            file.lock().map_err(|e| os_error(&e, &path))?;
        } else if file.try_lock().is_err() {
            return Err(PluginError::Timeout(format!(
                "The file lock '{}' could not be acquired.",
                path_str(&path)
            )));
        }
        HELD.with(|h| h.borrow_mut().push(path.clone()));
        Ok(Self { path, file: Some(file) })
    }
}

impl Drop for MutationLock {
    fn drop(&mut self) {
        HELD.with(|h| {
            let mut held = h.borrow_mut();
            if let Some(at) = held.iter().rposition(|p| p == &self.path) {
                held.remove(at);
            }
        });
        if let Some(file) = self.file.take() {
            let _ = file.unlock();
            drop(file);
            if cfg!(windows) {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }
}
