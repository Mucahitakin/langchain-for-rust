//! `config.toml` in the profile, the parts of Python's `model_config` the
//! command line uses.

use std::path::Path;

use toml_edit::{DocumentMut, Item, Table, value};

/// The settings read from `config.toml`. A missing or unreadable file gives
/// the defaults, as in Python.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Config {
    /// The whole file as JSON, for the sections read elsewhere.
    pub document: serde_json::Value,
    /// `[startup].read_project_dotenv`.
    pub read_project_dotenv: Option<bool>,
    /// `[models].default`.
    pub default_model: Option<String>,
    /// `[models].recent`.
    pub recent_model: Option<String>,
    /// `[agents].default`.
    pub default_agent: Option<String>,
    /// `[agents].recent`.
    pub recent_agent: Option<String>,
    /// `[threads].sort_order`: `updated_at` (default) or `created_at`.
    pub thread_sort_order: String,
    /// `[threads].relative_time`, true by default.
    pub thread_relative_time: bool,
    /// `[shell].allow_list`, as a string or a list.
    pub shell_allow_list: Option<Vec<String>>,
}

fn read_doc(path: &Path) -> Option<DocumentMut> {
    std::fs::read_to_string(path).ok()?.parse::<DocumentMut>().ok()
}

fn string_at(doc: &DocumentMut, table: &str, key: &str) -> Option<String> {
    doc.get(table)?
        .as_table_like()?
        .get(key)?
        .as_str()
        .map(str::to_owned)
        .filter(|s| !s.trim().is_empty())
}

impl Config {
    /// Reads `config.toml`.
    pub fn load(path: &Path) -> Self {
        let mut config = Self {
            thread_sort_order: "updated_at".into(),
            thread_relative_time: true,
            ..Self::default()
        };
        let Some(doc) = read_doc(path) else { return config };
        config.document = item_to_json(doc.as_item());
        config.read_project_dotenv = doc
            .get("startup")
            .and_then(Item::as_table_like)
            .and_then(|t| t.get("read_project_dotenv"))
            .and_then(Item::as_bool);
        config.default_model = string_at(&doc, "models", "default");
        config.recent_model = string_at(&doc, "models", "recent");
        config.default_agent = string_at(&doc, "agents", "default");
        config.recent_agent = string_at(&doc, "agents", "recent");
        if let Some(threads) = doc.get("threads").and_then(Item::as_table_like) {
            if let Some(order) = threads.get("sort_order").and_then(Item::as_str)
                && (order == "updated_at" || order == "created_at")
            {
                config.thread_sort_order = order.to_owned();
            }
            if let Some(relative) = threads.get("relative_time").and_then(Item::as_bool) {
                config.thread_relative_time = relative;
            }
        }
        if let Some(shell) = doc.get("shell").and_then(Item::as_table_like)
            && let Some(item) = shell.get("allow_list")
        {
            if let Some(text) = item.as_str() {
                config.shell_allow_list = Some(text.split(',').map(str::to_owned).collect());
            } else if let Some(array) = item.as_array() {
                config.shell_allow_list =
                    Some(array.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect());
            }
        }
        config
    }
}

/// Writes `[section].field = value`, Python's `_save_toml_field`.
///
/// # Errors
///
/// When the file cannot be read, parsed, or written.
pub fn save_field(path: &Path, section: &str, field: &str, text: &str) -> Result<(), String> {
    let mut doc = if path.exists() {
        std::fs::read_to_string(path)
            .map_err(|e| e.to_string())?
            .parse::<DocumentMut>()
            .map_err(|e| e.to_string())?
    } else {
        DocumentMut::new()
    };
    let existing = doc
        .get(section)
        .and_then(Item::as_table_like)
        .and_then(|t| t.get(field))
        .and_then(Item::as_str);
    if existing == Some(text) {
        return Ok(());
    }
    if !doc.contains_key(section) {
        doc.insert(section, Item::Table(Table::new()));
    }
    let table =
        doc[section].as_table_like_mut().ok_or_else(|| format!("[{section}] is not a table"))?;
    table.insert(field, value(text));
    write_atomic(path, &doc.to_string())
}

/// Writes a boolean `[section].field`, Python's `_save_toml_field` with a
/// `bool`.
///
/// # Errors
///
/// When the file cannot be read, parsed, or written.
pub fn save_bool_field(path: &Path, section: &str, field: &str, flag: bool) -> Result<(), String> {
    let mut doc = if path.exists() {
        std::fs::read_to_string(path)
            .map_err(|e| e.to_string())?
            .parse::<DocumentMut>()
            .map_err(|e| e.to_string())?
    } else {
        DocumentMut::new()
    };
    if !doc.contains_key(section) {
        doc.insert(section, Item::Table(Table::new()));
    }
    let table =
        doc[section].as_table_like_mut().ok_or_else(|| format!("[{section}] is not a table"))?;
    table.insert(field, value(flag));
    write_atomic(path, &doc.to_string())
}

/// Removes `[section].field`, Python's `_clear_model_field`: true when it is
/// gone, false when the file is unusable.
pub fn clear_field(path: &Path, section: &str, field: &str) -> bool {
    if !path.exists() {
        return true;
    }
    let Some(mut doc) = read_doc(path) else { return false };
    let Some(item) = doc.get_mut(section) else { return true };
    let Some(table) = item.as_table_like_mut() else { return false };
    if table.remove(field).is_none() {
        return true;
    }
    write_atomic(path, &doc.to_string()).is_ok()
}

/// Writes `[ui].field = value`, Python's `_save_ui_bool_result` mutation:
/// a malformed `[ui]` (not a table) is replaced, and `Ok(Some(...))` is
/// Python's repair message then.
///
/// # Errors
///
/// When the file cannot be read, parsed, or written: Python's
/// `could not update <path>: <reason>`.
pub fn save_ui_bool(path: &Path, field: &str, flag: bool) -> Result<Option<String>, String> {
    save_ui_value(path, &[field], value(flag))
}

/// Python's `_save_theme_preference_result` write: `[ui].theme = name`.
///
/// # Errors
///
/// When the file cannot be read, parsed or written.
pub fn save_ui_theme(path: &Path, name: &str) -> Result<Option<String>, String> {
    save_ui_value(path, &["theme"], value(name))
}

/// Python's `_save_terminal_theme_mapping_result` write:
/// `[ui.terminal_themes][term_program] = name`.
///
/// # Errors
///
/// When the file cannot be read, parsed or written.
pub fn save_terminal_theme(
    path: &Path,
    term_program: &str,
    name: &str,
) -> Result<Option<String>, String> {
    save_ui_value(path, &["terminal_themes", term_program], value(name))
}

fn save_ui_value(path: &Path, keys: &[&str], new_value: Item) -> Result<Option<String>, String> {
    let error = |e: String| format!("could not update {}: {e}", path.display());
    let mut doc = if path.exists() {
        std::fs::read_to_string(path)
            .map_err(|e| error(e.to_string()))?
            .parse::<DocumentMut>()
            .map_err(|e| error(e.to_string()))?
    } else {
        DocumentMut::new()
    };
    let mut repair = None;
    if doc.get("ui").is_some_and(|ui| ui.as_table_like().is_none()) {
        doc.remove("ui");
        repair = Some(
            "Existing [ui] was not a table and was replaced while saving UI settings.".to_owned(),
        );
    }
    if !doc.contains_key("ui") {
        doc.insert("ui", Item::Table(Table::new()));
    }
    let mut table =
        doc["ui"].as_table_like_mut().ok_or_else(|| error("[ui] is not a table".into()))?;
    let Some((last, parents)) = keys.split_last() else { return Ok(repair) };
    for key in parents {
        if table.get(key).is_none_or(|item| item.as_table_like().is_none()) {
            table.insert(key, Item::Table(Table::new()));
        }
        table = table
            .get_mut(key)
            .and_then(Item::as_table_like_mut)
            .ok_or_else(|| error(format!("[ui.{key}] is not a table")))?;
    }
    table.insert(last, new_value);
    write_atomic(path, &doc.to_string()).map_err(error)?;
    Ok(repair)
}

fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    let parent = path.parent().ok_or("the config file has no directory")?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let tmp = parent.join(format!(".config-{:016x}.tmp", std::process::id()));
    std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        e.to_string()
    })
}

/// A TOML item as JSON (dates as strings).
pub fn item_to_json(item: &Item) -> serde_json::Value {
    match item {
        Item::None => serde_json::Value::Null,
        Item::Value(v) => value_to_json(v),
        Item::Table(t) => serde_json::Value::Object(
            t.iter().map(|(k, v)| (k.to_owned(), item_to_json(v))).collect(),
        ),
        Item::ArrayOfTables(a) => serde_json::Value::Array(
            a.iter()
                .map(|t| {
                    serde_json::Value::Object(
                        t.iter().map(|(k, v)| (k.to_owned(), item_to_json(v))).collect(),
                    )
                })
                .collect(),
        ),
    }
}

fn value_to_json(v: &toml_edit::Value) -> serde_json::Value {
    use toml_edit::Value as V;
    match v {
        V::String(s) => serde_json::Value::String(s.value().clone()),
        V::Integer(i) => serde_json::Value::from(*i.value()),
        V::Float(f) => serde_json::Number::from_f64(*f.value())
            .map_or(serde_json::Value::Null, serde_json::Value::Number),
        V::Boolean(b) => serde_json::Value::Bool(*b.value()),
        V::Datetime(d) => serde_json::Value::String(d.value().to_string()),
        V::Array(a) => serde_json::Value::Array(a.iter().map(value_to_json).collect()),
        V::InlineTable(t) => serde_json::Value::Object(
            t.iter().map(|(k, v)| (k.to_owned(), value_to_json(v))).collect(),
        ),
    }
}
