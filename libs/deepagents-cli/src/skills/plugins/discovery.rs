//! Installing, updating, enabling and finding plugins, Python's
//! `plugins/discovery.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::manifest::{build_inventory, load_manifest};
use super::marketplace::{
    load_marketplace, load_marketplace_location, materialize_marketplace_source,
    materialize_plugin_source, parse_marketplace_source, unresolved_source_message,
};
use super::store::{
    self, MutationLock, cache_and_register_plugin, ensure_marketplace_cache_dir,
    ensure_plugin_data_dir, install_path_exists, load_available_plugin_updates,
    load_enabled_plugin_ids, load_installed_plugins, load_marketplace_records, plugin_data_dir,
    remove_marketplace_record, save_available_plugin_updates, save_marketplace_record,
    set_plugin_enabled,
};
use super::url::redact_urls_in_text;
use super::{
    BrokenPluginInstall, MarketplacePluginEntry, MarketplaceRecord, MarketplaceSource,
    PluginContext, PluginDiscoveryResult, PluginError, PluginInstance, PluginManifest,
    PluginMarketplace, PluginResult, PluginUpdate, PluginUpdateResult, split_plugin_id,
};
use crate::skills::util::{is_relative_to, path_str, resolve};

static REPORTED_BROKEN: Mutex<BTreeSet<(String, String)>> = Mutex::new(BTreeSet::new());

fn mkt(message: impl Into<String>) -> PluginError {
    PluginError::Marketplace(message.into())
}

/// Python's `add_local_marketplace`.
///
/// # Errors
///
/// An invalid catalog or the state file.
pub fn add_local_marketplace(
    ctx: &PluginContext<'_>,
    path: &Path,
) -> PluginResult<PluginMarketplace> {
    let _lock = MutationLock::acquire(ctx, true)?;
    let marketplace = load_marketplace(ctx, path)?;
    let root = path_str(&marketplace.root);
    save_marketplace_record(
        ctx,
        &MarketplaceRecord {
            name: marketplace.name.clone(),
            source_type: "directory".into(),
            source: root.clone(),
            install_location: root,
            git_ref: None,
        },
    )?;
    Ok(marketplace)
}

/// Python's `add_marketplace_source`.
///
/// # Errors
///
/// An invalid source, a failed clone or download, or the state file.
pub fn add_marketplace_source(
    ctx: &PluginContext<'_>,
    raw: &str,
) -> PluginResult<PluginMarketplace> {
    let _lock = MutationLock::acquire(ctx, true)?;
    let source = parse_marketplace_source(ctx, raw)?;
    let (marketplace, location) = materialize_marketplace_source(ctx, &source)?;
    let git_ref = match &source {
        MarketplaceSource::Repository { git_ref, .. } => git_ref.clone(),
        _ => None,
    };
    save_marketplace_record(
        ctx,
        &MarketplaceRecord {
            name: marketplace.name.clone(),
            source_type: source.source_type().to_owned(),
            source: source.value().to_owned(),
            install_location: path_str(&location),
            git_ref,
        },
    )?;
    Ok(marketplace)
}

/// Python's `remove_marketplace`: the marketplace and its plugins.
///
/// # Errors
///
/// A malformed state file.
pub fn remove_marketplace(ctx: &PluginContext<'_>, name: &str) -> PluginResult<bool> {
    let _lock = MutationLock::acquire(ctx, true)?;
    let Some(record) = load_marketplace_records(ctx, false)?.remove(name) else {
        return Ok(false);
    };
    let installed = load_installed_plugins(ctx, true)?;
    let enabled = load_enabled_plugin_ids(ctx, true)?;
    let ids: BTreeSet<String> = installed.into_keys().chain(enabled).collect();
    for plugin_id in ids {
        if let Ok((_, marketplace)) = split_plugin_id(&plugin_id)
            && marketplace == name
        {
            uninstall_plugin(ctx, &plugin_id)?;
        }
    }
    let removed = remove_marketplace_record(ctx, name)?;
    let resolved = resolve(Path::new(&record.install_location), ctx.cwd);
    let Ok(cache_root) = ensure_marketplace_cache_dir(ctx).map(|p| resolve(&p, ctx.cwd)) else {
        return Ok(removed);
    };
    if ["github", "git", "url"].contains(&record.source_type.as_str())
        && is_relative_to(&resolved, &cache_root)
    {
        if resolved.is_dir() {
            let _ = std::fs::remove_dir_all(&resolved);
        } else if resolved.is_file() {
            let _ = std::fs::remove_file(&resolved);
        }
    }
    Ok(removed)
}

fn require_installed_plugin(ctx: &PluginContext<'_>, plugin_id: &str) -> PluginResult<()> {
    if !load_installed_plugins(ctx, true)?.contains_key(plugin_id) {
        return Err(mkt(format!("Plugin {} is not installed", crate::paths::py_repr(plugin_id))));
    }
    Ok(())
}

/// Python's `set_installed_plugin_enabled`.
///
/// # Errors
///
/// Not installed, or the state file.
pub fn set_installed_plugin_enabled(
    ctx: &PluginContext<'_>,
    plugin_id: &str,
    enabled: bool,
) -> PluginResult<()> {
    let _lock = MutationLock::acquire(ctx, true)?;
    require_installed_plugin(ctx, plugin_id)?;
    set_plugin_enabled(ctx, plugin_id, enabled)?;
    if enabled {
        ensure_plugin_data_dir(ctx, plugin_id)?;
    }
    Ok(())
}

/// Python's `uninstall_plugin`.
///
/// # Errors
///
/// A malformed or unwritable state file.
pub fn uninstall_plugin(ctx: &PluginContext<'_>, plugin_id: &str) -> PluginResult<()> {
    let _lock = MutationLock::acquire(ctx, true)?;
    store::uninstall_plugin_record(ctx, plugin_id)
}

fn remote_marketplace_source(record: &MarketplaceRecord) -> Option<MarketplaceSource> {
    match record.source_type.as_str() {
        "github" | "git" => Some(MarketplaceSource::Repository {
            source_type: record.source_type.clone(),
            value: record.source.clone(),
            git_ref: record.git_ref.clone(),
        }),
        "url" => Some(MarketplaceSource::Url { value: record.source.clone() }),
        _ => None,
    }
}

/// Python's `load_record_marketplace`: the cached catalog, the default one
/// fetched on first browse.
///
/// # Errors
///
/// Offline, another plugin operation running, or a missing catalog.
pub fn load_record_marketplace(
    ctx: &PluginContext<'_>,
    record: &MarketplaceRecord,
    refresh_missing: bool,
) -> PluginResult<PluginMarketplace> {
    let location = PathBuf::from(&record.install_location);
    let refresh_missing = refresh_missing
        || (record.name == store::DEFAULT_MARKETPLACE
            && record.source_type == "github"
            && record.source == store::DEFAULT_MARKETPLACE_SOURCE);
    let source = if refresh_missing { remote_marketplace_source(record) } else { None };
    if let Some(source) = source
        && !location.exists()
    {
        if super::manifest::env_truthy(ctx.env, "DEEPAGENTS_CODE_OFFLINE") {
            return Err(mkt(format!(
                "Marketplace {} is not cached; connect to browse it",
                crate::paths::py_repr(&record.name)
            )));
        }
        let _lock = match MutationLock::acquire(ctx, false) {
            Ok(lock) => lock,
            Err(PluginError::Timeout(_)) => {
                return Err(mkt(
                    "Another plugin operation is in progress; retry browsing when it finishes",
                ));
            }
            Err(other) => return Err(other),
        };
        if location.exists() {
            return load_marketplace_location(ctx, &location);
        }
        let (marketplace, location) = materialize_marketplace_source(ctx, &source)?;
        let mut updated = record.clone();
        updated.install_location = path_str(&location);
        save_marketplace_record(ctx, &updated)?;
        return Ok(marketplace);
    }
    load_marketplace_location(ctx, &location)
}

fn resolve_marketplace_and_entry(
    ctx: &PluginContext<'_>,
    plugin_id: &str,
    refresh_missing: bool,
) -> PluginResult<(PluginMarketplace, MarketplacePluginEntry)> {
    let (plugin_name, marketplace_name) =
        split_plugin_id(plugin_id).map_err(|e| mkt(e.message()))?;
    let Some(record) = load_marketplace_records(ctx, false)?.remove(&marketplace_name) else {
        return Err(mkt(format!(
            "Marketplace {} is not configured",
            crate::paths::py_repr(&marketplace_name)
        )));
    };
    let marketplace = load_record_marketplace(ctx, &record, refresh_missing)?;
    let Some(entry) = marketplace.plugins.iter().find(|p| p.name == plugin_name).cloned() else {
        return Err(mkt(format!(
            "Plugin {} not found in marketplace {marketplace_name}",
            crate::paths::py_repr(plugin_id)
        )));
    };
    Ok((marketplace, entry))
}

/// Python's `_inspect_plugin` (the plugin manager's preview): downloads
/// and inventories one plugin without installing or executing it.
///
/// # Errors
///
/// The source cannot be materialized, or its inventory cannot be read.
pub fn inspect_plugin(ctx: &PluginContext<'_>, plugin_id: &str) -> PluginResult<PluginInstance> {
    let _lock = MutationLock::acquire(ctx, true)?;
    let (marketplace, entry) = resolve_marketplace_and_entry(ctx, plugin_id, false)?;
    let mut rejections = Vec::new();
    let Some(root) = materialize_plugin_source(ctx, &marketplace, &entry, &mut rejections)? else {
        return Err(mkt(unresolved_source_message(plugin_id, &entry, &rejections)));
    };
    let (instance, warnings) =
        plugin_from_install_path(ctx, plugin_id, &root, &marketplace.name, &entry.name);
    let instance = match instance {
        Some(instance) if warnings.is_empty() => instance,
        _ => {
            let message = if warnings.is_empty() {
                "Could not inspect plugin contents.".to_owned()
            } else {
                warnings.join("; ")
            };
            return Err(mkt(message));
        }
    };
    for path in instance.inventory.mcp_files.iter().chain(&instance.inventory.hook_files) {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if path.extension().is_some_and(|e| e == "mcpb" || e == "dxt") {
            return Err(mkt(format!("Cannot inspect unsupported MCP bundle: {name}")));
        }
        let text = std::fs::read_to_string(path)?;
        let document: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| PluginError::Value(e.to_string()))?;
        if !document.is_object() {
            return Err(mkt(format!("Cannot inspect {name}: expected a JSON object.")));
        }
    }
    Ok(instance)
}

/// Python's `install_plugin`: copies the plugin into the versioned cache,
/// records and enables it.
///
/// # Errors
///
/// An unknown plugin or marketplace, an unsupported source, or a copy that
/// does not load.
pub fn install_plugin(ctx: &PluginContext<'_>, plugin_id: &str) -> PluginResult<PluginInstance> {
    let _lock = MutationLock::acquire(ctx, true)?;
    let installed = load_installed_plugins(ctx, true)?;
    load_enabled_plugin_ids(ctx, true)?;
    let (marketplace, entry) = resolve_marketplace_and_entry(ctx, plugin_id, false)?;
    let refresh = installed.get(plugin_id).is_some_and(|e| !install_path_exists(&e.install_path));
    let cache_path = copy_plugin_to_cache(ctx, plugin_id, &marketplace, &entry, refresh)?;
    set_plugin_enabled(ctx, plugin_id, true)?;
    ensure_plugin_data_dir(ctx, plugin_id)?;
    match plugin_from_install_path(ctx, plugin_id, &cache_path, &marketplace.name, &entry.name) {
        (Some(instance), _) => Ok(instance),
        (None, warnings) => {
            store::uninstall_plugin_record(ctx, plugin_id)?;
            Err(mkt(format!(
                "Installed {plugin_id} but failed to load from cache: {}",
                warnings.join("; ")
            )))
        }
    }
}

/// Python's `reinstall_plugin`: replaces the cached copy.
///
/// # Errors
///
/// Not installed, an unresolvable source, or a copy that does not load.
pub fn reinstall_plugin(ctx: &PluginContext<'_>, plugin_id: &str) -> PluginResult<PluginInstance> {
    let _lock = MutationLock::acquire(ctx, true)?;
    require_installed_plugin(ctx, plugin_id)?;
    load_enabled_plugin_ids(ctx, true)?;
    let (marketplace, entry) = resolve_marketplace_and_entry(ctx, plugin_id, true)?;
    let cache_path = copy_plugin_to_cache(ctx, plugin_id, &marketplace, &entry, true)?;
    let (instance, warnings) =
        plugin_from_install_path(ctx, plugin_id, &cache_path, &marketplace.name, &entry.name);
    let Some(instance) = instance else {
        return Err(mkt(format!(
            "Reinstalled {plugin_id} but failed to load it: {}",
            warnings.join("; ")
        )));
    };
    if let Ok(mut reported) = REPORTED_BROKEN.lock() {
        reported.retain(|(id, _)| id != plugin_id);
    }
    Ok(instance)
}

fn validate_plugin_copy(
    ctx: &PluginContext<'_>,
    root: &Path,
    plugin_id: &str,
    fallback_name: &str,
) -> PluginResult<()> {
    let loaded = load_manifest(root, Some(fallback_name), ctx.env, ctx.cwd)
        .map_err(|e| mkt(format!("Cannot install {plugin_id}: {e}")))?;
    let (manifest, warnings) = match loaded {
        Some((manifest, _, warnings)) => (Some(manifest), warnings),
        None => (None, Vec::new()),
    };
    build_inventory(root, manifest.as_ref(), &warnings, ctx.cwd);
    Ok(())
}

fn copy_plugin_to_cache(
    ctx: &PluginContext<'_>,
    plugin_id: &str,
    marketplace: &PluginMarketplace,
    entry: &MarketplacePluginEntry,
    refresh: bool,
) -> PluginResult<PathBuf> {
    let mut rejections = Vec::new();
    let Some(source_root) = materialize_plugin_source(ctx, marketplace, entry, &mut rejections)?
    else {
        return Err(mkt(unresolved_source_message(plugin_id, entry, &rejections)));
    };
    let loaded = load_manifest(&source_root, Some(&entry.name), ctx.env, ctx.cwd)
        .map_err(|e| mkt(format!("Cannot install {plugin_id}: {e}")))?;
    let version = loaded.as_ref().and_then(|(m, _, _)| m.version.clone());
    for warning in loaded.iter().flat_map(|(_, _, w)| w) {
        tracing::debug!("Plugin install warning for {plugin_id}: {warning}");
    }
    let validate = |root: &Path| validate_plugin_copy(ctx, root, plugin_id, &entry.name);
    cache_and_register_plugin(ctx, plugin_id, &source_root, version.as_deref(), &validate, refresh)
}

/// Python's `_plugin_from_install_path`.
pub fn plugin_from_install_path(
    ctx: &PluginContext<'_>,
    plugin_id: &str,
    root: &Path,
    marketplace_name: &str,
    fallback_name: &str,
) -> (Option<PluginInstance>, Vec<String>) {
    let loaded = match load_manifest(root, Some(fallback_name), ctx.env, ctx.cwd) {
        Ok(loaded) => loaded,
        Err(e) => return (None, vec![format!("Skipping plugin {plugin_id}: {e}")]),
    };
    let (manifest, warnings) = match loaded {
        Some((manifest, _, warnings)) => (Some(manifest), warnings),
        None => (None, Vec::new()),
    };
    let name = manifest
        .as_ref()
        .and_then(|m| m.name.clone())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| fallback_name.to_owned());
    let inventory = build_inventory(root, manifest.as_ref(), &warnings, ctx.cwd);
    let warnings = inventory.warnings.clone();
    let instance = PluginInstance {
        plugin_id: plugin_id.to_owned(),
        name,
        marketplace: marketplace_name.to_owned(),
        version: manifest.as_ref().and_then(|m| m.version.clone()),
        root: root.to_path_buf(),
        data_dir: plugin_data_dir(ctx, plugin_id),
        manifest,
        inventory,
    };
    (Some(instance), warnings)
}

/// Python's `plugin_auto_update_setting`: `[plugins].auto_update`, true by
/// default.
pub fn plugin_auto_update_setting(config: &crate::config::Config) -> (bool, &'static str) {
    match config.document.pointer("/plugins/auto_update") {
        Some(serde_json::Value::Bool(value)) => (*value, "config"),
        _ => (true, "default"),
    }
}

struct PendingUpdate {
    plugin_id: String,
    entry: MarketplacePluginEntry,
    source_root: PathBuf,
    manifest: PluginManifest,
    update: PluginUpdate,
}

fn refresh_marketplace(
    ctx: &PluginContext<'_>,
    record: &MarketplaceRecord,
    include_local: bool,
    errors: &mut Vec<String>,
) -> Option<PluginMarketplace> {
    let source = match record.source_type.as_str() {
        "directory" | "file" if include_local => Some(MarketplaceSource::Local {
            source_type: record.source_type.clone(),
            value: record.source.clone(),
        }),
        _ => remote_marketplace_source(record),
    }?;
    let result = materialize_marketplace_source(ctx, &source).and_then(|(marketplace, _)| {
        if marketplace.name != record.name {
            return Err(mkt(format!(
                "Marketplace {} now declares the name {}",
                crate::paths::py_repr(&record.name),
                crate::paths::py_repr(&marketplace.name)
            )));
        }
        Ok(marketplace)
    });
    match result {
        Ok(marketplace) => Some(marketplace),
        Err(error) => {
            let detail = redact_urls_in_text(error.message());
            tracing::warn!("Could not refresh plugin marketplace {}: {detail}", record.name);
            errors.push(format!("Could not refresh marketplace {}: {detail}", record.name));
            None
        }
    }
}

fn pending_update(
    ctx: &PluginContext<'_>,
    marketplace: &PluginMarketplace,
    plugin_id: &str,
    installed_version: Option<&str>,
) -> PluginResult<Option<PendingUpdate>> {
    let (plugin_name, _) = split_plugin_id(plugin_id)?;
    let Some(entry) = marketplace.plugins.iter().find(|p| p.name == plugin_name).cloned() else {
        return Err(mkt(format!(
            "Plugin {} not found in marketplace {}",
            crate::paths::py_repr(plugin_id),
            marketplace.name
        )));
    };
    let mut rejections = Vec::new();
    let Some(source_root) = materialize_plugin_source(ctx, marketplace, &entry, &mut rejections)?
    else {
        return Err(mkt(unresolved_source_message(plugin_id, &entry, &rejections)));
    };
    let Some((manifest, _, _)) = load_manifest(&source_root, Some(&entry.name), ctx.env, ctx.cwd)?
    else {
        return Ok(None);
    };
    let Some(version) = manifest.version.clone().filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    if manifest.name.as_deref() != Some(plugin_name.as_str())
        || Some(version.as_str()) == installed_version
    {
        return Ok(None);
    }
    let update = PluginUpdate {
        plugin_id: plugin_id.to_owned(),
        installed_version: installed_version.map(str::to_owned),
        available_version: version,
    };
    Ok(Some(PendingUpdate {
        plugin_id: plugin_id.to_owned(),
        entry,
        source_root,
        manifest,
        update,
    }))
}

fn collect_updates(
    ctx: &PluginContext<'_>,
    targets: &BTreeSet<String>,
    include_local: bool,
    refresh_all: bool,
    should_install: &dyn Fn(&PluginManifest) -> bool,
) -> PluginResult<(PluginUpdateResult, BTreeSet<String>)> {
    let records = load_marketplace_records(ctx, true)?;
    let installed = load_installed_plugins(ctx, true)?;
    let mut result = PluginUpdateResult::default();
    let mut checked = BTreeSet::new();
    for (name, record) in &records {
        let plugin_ids: Vec<&String> = targets
            .iter()
            .filter(|id| id.rsplit_once('@').map_or(id.as_str(), |(_, m)| m) == name)
            .filter(|id| installed.contains_key(*id))
            .collect();
        if plugin_ids.is_empty()
            && (!refresh_all
                || (record.name == store::DEFAULT_MARKETPLACE
                    && !Path::new(&record.install_location).exists()))
        {
            continue;
        }
        let Some(marketplace) = refresh_marketplace(ctx, record, include_local, &mut result.errors)
        else {
            continue;
        };
        for plugin_id in plugin_ids {
            let installed_version = installed.get(plugin_id).and_then(|e| e.version.clone());
            let outcome = (|| -> PluginResult<()> {
                let pending =
                    pending_update(ctx, &marketplace, plugin_id, installed_version.as_deref())?;
                checked.insert(plugin_id.clone());
                let Some(pending) = pending else {
                    if installed_version.is_none() {
                        result.unversioned.push(plugin_id.clone());
                    }
                    return Ok(());
                };
                if !should_install(&pending.manifest) {
                    result.available.push(pending.update);
                    return Ok(());
                }
                let validate = |root: &Path| {
                    validate_plugin_copy(ctx, root, &pending.plugin_id, &pending.entry.name)
                };
                cache_and_register_plugin(
                    ctx,
                    &pending.plugin_id,
                    &pending.source_root,
                    Some(&pending.update.available_version),
                    &validate,
                    false,
                )?;
                result.updated.push(pending.update);
                Ok(())
            })();
            if let Err(error) = outcome {
                let detail = redact_urls_in_text(error.message());
                tracing::warn!("Could not update plugin {plugin_id}: {detail}");
                result.errors.push(format!("Could not update plugin {plugin_id}: {detail}"));
            }
        }
    }
    Ok((result, checked))
}

fn record_available_updates(
    ctx: &PluginContext<'_>,
    mut result: PluginUpdateResult,
    checked: &BTreeSet<String>,
) -> PluginUpdateResult {
    let previous = load_available_plugin_updates(ctx);
    let mut current: BTreeMap<String, String> = previous
        .iter()
        .filter(|(id, _)| !checked.contains(*id))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for update in &result.available {
        current.insert(update.plugin_id.clone(), update.available_version.clone());
    }
    if current != previous && save_available_plugin_updates(ctx, &current).is_err() {
        tracing::warn!("Could not save available plugin updates");
    }
    result.newly_available = result
        .available
        .iter()
        .filter(|u| previous.get(&u.plugin_id) != Some(&u.available_version))
        .cloned()
        .collect();
    result
}

/// Python's `available_updates_message`.
pub fn available_updates_message(updates: &[PluginUpdate], arrow: &str) -> String {
    if let [update] = updates {
        let name = update.plugin_id.rsplit_once('@').map_or(update.plugin_id.as_str(), |(n, _)| n);
        return format!(
            "Plugin update available: {name} {} {arrow} {}. Open /plugins to update.",
            update.installed_label(),
            update.available_version
        );
    }
    format!("Updates available for {} plugins. Open /plugins to update.", updates.len())
}

/// Python's `unversioned_plugin_message`.
pub fn unversioned_plugin_message(plugin_id: &str) -> String {
    format!(
        "{plugin_id} is unversioned; can't check for updates. Run `dcode plugin reinstall \
         {plugin_id}` to refresh it."
    )
}

/// Python's `check_plugin_updates`: the startup check (remote marketplaces
/// refreshed, `autoUpdate` plugins installed, others reported).
pub fn check_plugin_updates(
    ctx: &PluginContext<'_>,
    config: &crate::config::Config,
) -> PluginUpdateResult {
    if super::manifest::env_truthy(ctx.env, "DEEPAGENTS_CODE_OFFLINE")
        || !plugin_auto_update_setting(config).0
    {
        return PluginUpdateResult::default();
    }
    let Ok(_lock) = MutationLock::acquire(ctx, false) else {
        tracing::debug!("Skipping plugin update check because another mutation holds the lock");
        return PluginUpdateResult::default();
    };
    let Ok(targets) = load_enabled_plugin_ids(ctx, true) else {
        return PluginUpdateResult::default();
    };
    match collect_updates(ctx, &targets, false, true, &|m: &PluginManifest| m.auto_update) {
        Ok((result, checked)) => record_available_updates(ctx, result, &checked),
        Err(_) => PluginUpdateResult::default(),
    }
}

/// Python's `update_plugins`.
///
/// # Errors
///
/// A requested plugin that is not installed, or a state file.
pub fn update_plugins(
    ctx: &PluginContext<'_>,
    plugin_ids: &[String],
    check_only: bool,
) -> PluginResult<PluginUpdateResult> {
    let _lock = MutationLock::acquire(ctx, true)?;
    let installed = load_installed_plugins(ctx, true)?;
    let targets: BTreeSet<String> = if plugin_ids.is_empty() {
        installed.keys().cloned().collect()
    } else {
        plugin_ids.iter().cloned().collect()
    };
    if let Some(missing) = targets.iter().find(|id| !installed.contains_key(*id)) {
        return Err(mkt(format!("Plugin {} is not installed", crate::paths::py_repr(missing))));
    }
    let (result, _) = collect_updates(ctx, &targets, true, false, &|_| !check_only)?;
    if !result.updated.is_empty() {
        let mut remaining = load_available_plugin_updates(ctx);
        for update in &result.updated {
            remaining.remove(&update.plugin_id);
        }
        save_available_plugin_updates(ctx, &remaining)?;
    }
    Ok(result)
}

/// Python's `discover_plugins`: enabled plugins from their install paths.
pub fn discover_plugins(ctx: &PluginContext<'_>) -> PluginDiscoveryResult {
    let enabled = load_enabled_plugin_ids(ctx, false).unwrap_or_default();
    let installed = load_installed_plugins(ctx, false).unwrap_or_default();
    let mut result = PluginDiscoveryResult::default();
    for plugin_id in enabled {
        let Ok((plugin_name, marketplace_name)) = split_plugin_id(&plugin_id) else {
            result
                .warnings
                .push(format!("Ignoring invalid plugin id {}", crate::paths::py_repr(&plugin_id)));
            continue;
        };
        let Some(entry) = installed.get(&plugin_id) else {
            result.warnings.push(format!(
                "Plugin {plugin_id} is enabled but not installed (missing installed_plugins.json \
                 entry); run install to fix this"
            ));
            continue;
        };
        let root = PathBuf::from(&entry.install_path);
        if !root.is_dir() {
            tracing::debug!(
                "Plugin {plugin_id} is enabled but its install path {} is not a directory",
                entry.install_path
            );
            result.broken.push(BrokenPluginInstall {
                plugin_id: plugin_id.clone(),
                install_path: entry.install_path.clone(),
            });
            continue;
        }
        let (plugin, warnings) =
            plugin_from_install_path(ctx, &plugin_id, &root, &marketplace_name, &plugin_name);
        result.warnings.extend(warnings);
        if let Some(plugin) = plugin {
            result.plugins.push(plugin);
        }
    }
    result
}

/// Python's `claim_broken_install_notices`: broken installs not yet shown
/// in this process.
pub fn claim_broken_install_notices(broken: &[BrokenPluginInstall]) -> Vec<BrokenPluginInstall> {
    let Ok(mut reported) = REPORTED_BROKEN.lock() else { return Vec::new() };
    let fresh: Vec<BrokenPluginInstall> = broken
        .iter()
        .filter(|b| !reported.contains(&(b.plugin_id.clone(), b.install_path.clone())))
        .cloned()
        .collect();
    for item in &fresh {
        reported.insert((item.plugin_id.clone(), item.install_path.clone()));
    }
    fresh
}

/// Python's `list_available_plugins`: `(plugin_id, description, enabled)`.
///
/// # Errors
///
/// A failure other than a marketplace's own (which becomes a row).
pub fn list_available_plugins(
    ctx: &PluginContext<'_>,
) -> PluginResult<Vec<(String, String, bool)>> {
    let records = load_marketplace_records(ctx, false)?;
    let enabled = load_enabled_plugin_ids(ctx, false)?;
    let mut rows = Vec::new();
    for (name, record) in &records {
        let marketplace = match load_record_marketplace(ctx, record, false) {
            Ok(marketplace) => marketplace,
            Err(PluginError::Marketplace(message)) => {
                rows.push((format!("<marketplace:{name}>"), message, false));
                continue;
            }
            Err(other) => return Err(other),
        };
        for plugin in &marketplace.plugins {
            let plugin_id = format!("{}@{}", plugin.name, marketplace.name);
            let on = enabled.contains(&plugin_id);
            rows.push((plugin_id, plugin.description.clone().unwrap_or_default(), on));
        }
    }
    Ok(rows)
}

/// Python's `list_installed_plugin_ids`.
pub fn list_installed_plugin_ids(ctx: &PluginContext<'_>) -> BTreeSet<String> {
    load_installed_plugins(ctx, false).unwrap_or_default().into_keys().collect()
}
