//! Python's `mcp_disabled.py`: the `[mcp].disabled_servers` deny list the
//! `/mcp` viewer's F2 edits, merged with the managed deny list.

use std::collections::BTreeSet;
use std::path::Path;

use toml_edit::{Array, Item, value};

use crate::configuration::{PyValue, TomlSnapshot};

/// Python's `_strict_entries` for a managed list; the error is the
/// `Invalid` reason.
fn strict_entries(value: &PyValue, section: &str, key: &str) -> Result<BTreeSet<String>, String> {
    if let Some(text) = value.as_str() {
        return Ok(text
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect());
    }
    let PyValue::List(items) = value else {
        return Err(format!(
            "[{section}].{key} must be an array of server names, got {}",
            value.type_name()
        ));
    };
    let names: BTreeSet<String> = items
        .iter()
        .filter_map(PyValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    let discarded = items.iter().filter(|i| i.as_str().is_none_or(|s| s.trim().is_empty())).count();
    if discarded > 0 {
        tracing::warn!("Dropped {discarded} unusable entry/entries from managed [{section}].{key}");
    }
    Ok(names)
}

/// Python's `_managed_disabled_servers`: the managed deny list, or the
/// `ManagedConfigError` text when the managed source cannot be trusted.
///
/// # Errors
///
/// The managed source is unusable or its list is invalid.
pub fn managed_disabled_servers(snapshot: &TomlSnapshot) -> Result<BTreeSet<String>, String> {
    if !snapshot.status.usable() {
        return Err(crate::reload::managed_status_error(&snapshot.status));
    }
    for (section_name, key) in [("mcp", "disabled_servers"), ("mcp_disabled", "servers")] {
        let Some(section) = snapshot.data.get(section_name) else { continue };
        if matches!(section, PyValue::None) {
            continue;
        }
        if section.as_dict().is_none() {
            let reason = format!("[{section_name}] must be a table, got {}", section.type_name());
            return Err(corrupt(snapshot, reason));
        }
        let Some(entries) = section.get(key) else { continue };
        return strict_entries(entries, section_name, key).map_err(|r| corrupt(snapshot, r));
    }
    Ok(BTreeSet::new())
}

fn corrupt(snapshot: &TomlSnapshot, reason: String) -> String {
    let mut status = snapshot.status.clone();
    status.health = crate::configuration::ProviderHealth::Corrupt;
    status.detail = Some(reason);
    crate::reload::managed_status_error(&status)
}

/// Python's `is_server_disabled`: in the user or managed deny list; an
/// unreadable managed policy counts as disabled.
pub fn is_server_disabled(server: &str, config_path: &Path, managed: &TomlSnapshot) -> bool {
    match managed_disabled_servers(managed) {
        Ok(denied) => {
            denied.contains(server)
                || super::trust::get_disabled_servers(config_path).contains(server)
        }
        Err(_) => {
            tracing::error!("Managed MCP policy is unreadable; treating '{server}' as disabled.");
            true
        }
    }
}

/// Python's `set_server_disabled`: `(ok, detail)`. `detail` is the error
/// when `ok` is false, or the managed-shadow notice when the user list
/// changed but managed config keeps the server disabled.
pub fn set_server_disabled(
    server: &str,
    disabled: bool,
    config_path: &Path,
    managed: &TomlSnapshot,
) -> (bool, Option<String>) {
    if let Err(error) = super::trust::read_user_config(config_path) {
        tracing::warn!("Could not read MCP disabled config at {}: {error}", config_path.display());
        return (false, Some(format!("could not load {}: {error}", config_path.display())));
    }
    let managed_denied = match managed_disabled_servers(managed) {
        Ok(denied) => denied.contains(server),
        Err(error) if !disabled => return (false, Some(error)),
        Err(_) => false,
    };
    let shadowed = (managed_denied && !disabled).then(|| {
        format!("MCP server {} remains disabled by managed config.", crate::paths::py_repr(server))
    });
    match save_disabled_entry(server, disabled, config_path) {
        Ok(()) => (true, shadowed),
        Err(error) => {
            tracing::error!("Failed to save config to {}: {error}", config_path.display());
            (false, Some(error))
        }
    }
}

/// Python's `_save_disabled_entry`.
fn save_disabled_entry(server: &str, disabled: bool, config_path: &Path) -> Result<(), String> {
    let mut doc = super::trust::load_doc(config_path)?;
    let mut entries = super::trust::get_disabled_servers(config_path);
    if disabled {
        entries.insert(server.to_owned());
    } else {
        entries.remove(server);
    }
    let before_list = doc.get("mcp").and_then(|m| m.get("disabled_servers")).map(|i| i.to_string());
    let had_legacy = doc.contains_key("mcp_disabled");
    if !doc.get("mcp").is_some_and(Item::is_table) {
        doc.insert("mcp", Item::Table(toml_edit::Table::new()));
    }
    let array: Array = entries.iter().map(String::as_str).collect();
    if let Some(table) = doc["mcp"].as_table_mut() {
        table.insert("disabled_servers", value(array));
    }
    // Python's `_remove_legacy_disabled_section`.
    let mut drop_legacy = false;
    match doc.get_mut("mcp_disabled") {
        Some(Item::Table(legacy)) => {
            legacy.remove("servers");
            drop_legacy = legacy.is_empty();
        }
        Some(_) => drop_legacy = true,
        None => {}
    }
    if drop_legacy {
        doc.remove("mcp_disabled");
    }
    let after_list = doc.get("mcp").and_then(|m| m.get("disabled_servers")).map(|i| i.to_string());
    if before_list.as_deref().map(str::trim) == after_list.as_deref().map(str::trim)
        && had_legacy == doc.contains_key("mcp_disabled")
    {
        return Ok(());
    }
    super::trust::write_doc(config_path, &doc)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn toggling_writes_the_sorted_list_and_drops_the_legacy_key() {
        let dir = std::env::temp_dir().join(format!("mcp-disabled-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(&path, "[mcp_disabled]\nservers = [\"b\"]\n").unwrap();
        let managed = TomlSnapshot::declaring_nothing("managed");
        assert_eq!(set_server_disabled("a", true, &path, &managed), (true, None));
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("disabled_servers = [\"a\", \"b\"]"), "{text}");
        assert!(!text.contains("mcp_disabled"), "{text}");
        assert!(is_server_disabled("a", &path, &managed));
        assert_eq!(set_server_disabled("a", false, &path, &managed), (true, None));
        assert!(!is_server_disabled("a", &path, &managed));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
