//! Registry of pending actionable notifications, Python's
//! `notifications.py`, and the notices built for missing tools
//! (`build_missing_tool_notification` of `main.py`).

use crate::env::Env;

/// Stable identifiers for notification actions, Python's `ActionId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActionId {
    /// Persist a suppression entry so the notice isn't re-raised.
    Suppress,
    /// Copy the install command to the clipboard.
    CopyInstall,
    /// Open the associated URL in the browser.
    OpenWebsite,
    /// Open the API-key prompt `/auth` uses.
    EnterApiKey,
    /// Run the upgrade command.
    Install,
    /// Remind again next launch.
    SkipOnce,
    /// Silence until a newer version ships.
    SkipVersion,
}

impl ActionId {
    /// Python's string value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Suppress => "suppress",
            Self::CopyInstall => "copy_install",
            Self::OpenWebsite => "open_website",
            Self::EnterApiKey => "enter_api_key",
            Self::Install => "install",
            Self::SkipOnce => "skip_once",
            Self::SkipVersion => "skip_version",
        }
    }

    /// Python's `IN_PLACE_ACTIONS`: handled without closing the center.
    pub fn in_place(self) -> bool {
        matches!(self, Self::EnterApiKey)
    }
}

/// One action row, Python's `NotificationAction`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotificationAction {
    /// The action.
    pub action_id: ActionId,
    /// Its label.
    pub label: String,
    /// Rendered bold and initially selected in the detail modal.
    pub primary: bool,
}

impl NotificationAction {
    fn new(action_id: ActionId, label: &str, primary: bool) -> Self {
        Self { action_id, label: label.to_owned(), primary }
    }
}

/// Python's `MissingDepPayload`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingDepPayload {
    /// The missing tool (`ripgrep`, `tavily`).
    pub tool: String,
    /// The command that installs it.
    pub install_command: Option<String>,
    /// Install guide or sign-up URL.
    pub url: Option<String>,
}

/// Python's `UpdateAvailablePayload`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateAvailablePayload {
    /// The version offered.
    pub latest: String,
    /// The command that upgrades to it.
    pub upgrade_cmd: String,
}

/// Kind-specific data, Python's `Payload`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Payload {
    /// A missing dependency.
    MissingDep(MissingDepPayload),
    /// An available update.
    UpdateAvailable(UpdateAvailablePayload),
}

/// A notice waiting for user action, Python's `PendingNotification`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingNotification {
    /// Dedupe and removal key.
    pub key: String,
    /// One-line heading.
    pub title: String,
    /// Longer description.
    pub body: String,
    /// The actions, at least one, at most one primary.
    pub actions: Vec<NotificationAction>,
    /// Kind-specific data.
    pub payload: Payload,
}

impl PendingNotification {
    /// Python's `__post_init__` checks.
    ///
    /// # Errors
    ///
    /// An empty key, no actions, or more than one primary action.
    pub fn new(
        key: impl Into<String>,
        title: impl Into<String>,
        body: impl Into<String>,
        actions: Vec<NotificationAction>,
        payload: Payload,
    ) -> Result<Self, String> {
        let key = key.into();
        if key.is_empty() {
            return Err("PendingNotification.key must be non-empty".into());
        }
        if actions.is_empty() {
            return Err(format!("PendingNotification '{key}' must declare at least one action"));
        }
        let primaries = actions.iter().filter(|a| a.primary).count();
        if primaries > 1 {
            return Err(format!(
                "PendingNotification '{key}' has {primaries} primary actions; at most one is \
                 allowed"
            ));
        }
        Ok(Self { key, title: title.into(), body: body.into(), actions, payload })
    }

    /// Python's `_action_label`: the label of `action_id`, or its value.
    pub fn action_label(&self, action_id: ActionId) -> String {
        self.actions
            .iter()
            .find(|a| a.action_id == action_id)
            .map_or_else(|| action_id.as_str().to_owned(), |a| a.label.clone())
    }
}

/// In-memory store of pending notifications, Python's
/// `NotificationRegistry`, with the key-to-toast binding.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NotificationRegistry {
    entries: Vec<PendingNotification>,
    toasts: Vec<(String, u64)>,
}

impl NotificationRegistry {
    /// Adds or replaces (in place) the entry with the same key; drops its
    /// old toast binding.
    pub fn add(&mut self, notification: PendingNotification) {
        self.toasts.retain(|(key, _)| *key != notification.key);
        match self.entries.iter_mut().find(|e| e.key == notification.key) {
            Some(slot) => *slot = notification,
            None => self.entries.push(notification),
        }
    }

    /// Removes the entry and its toast binding.
    pub fn remove(&mut self, key: &str) -> Option<PendingNotification> {
        self.toasts.retain(|(k, _)| k != key);
        let index = self.entries.iter().position(|e| e.key == key)?;
        Some(self.entries.remove(index))
    }

    /// The entry for `key`.
    pub fn get(&self, key: &str) -> Option<&PendingNotification> {
        self.entries.iter().find(|e| e.key == key)
    }

    /// Binds a toast to an existing entry; unknown keys are ignored.
    pub fn bind_toast(&mut self, key: &str, toast: u64) {
        if self.get(key).is_none() {
            tracing::warn!("bind_toast called for unknown key '{key}'; ignoring");
            return;
        }
        self.toasts.retain(|(k, _)| k != key);
        self.toasts.push((key.to_owned(), toast));
    }

    /// The toast bound to `key`.
    pub fn toast_identity_for(&self, key: &str) -> Option<u64> {
        self.toasts.iter().find(|(k, _)| k == key).map(|(_, t)| *t)
    }

    /// Drops the binding of `toast`, keeping the entry.
    pub fn unbind_toast(&mut self, toast: u64) {
        self.toasts.retain(|(_, t)| *t != toast);
    }

    /// The key bound to `toast`.
    pub fn key_for_toast(&self, toast: u64) -> Option<&str> {
        self.toasts.iter().find(|(_, t)| *t == toast).map(|(k, _)| k.as_str())
    }

    /// Whether `toast` is bound to an entry.
    pub fn is_actionable_toast(&self, toast: u64) -> bool {
        self.key_for_toast(toast).is_some()
    }

    /// All entries in insertion order.
    pub fn list_all(&self) -> Vec<PendingNotification> {
        self.entries.clone()
    }

    /// How many are pending.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Nothing is pending.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Removes everything.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.toasts.clear();
    }
}

/// Python's `build_missing_tool_notification`.
pub fn build_missing_tool_notification(tool: &str, env: &Env) -> PendingNotification {
    let suppress =
        NotificationAction::new(ActionId::Suppress, "Don't show notification again", false);
    let (key, title, body, actions, payload) = match tool {
        "ripgrep" => {
            let hint = crate::optional_tools::ripgrep_install_hint(env);
            let (actions, payload) = if hint.starts_with("http") {
                (
                    vec![
                        NotificationAction::new(
                            ActionId::OpenWebsite,
                            "Open installation guide",
                            true,
                        ),
                        suppress,
                    ],
                    MissingDepPayload {
                        tool: "ripgrep".into(),
                        install_command: None,
                        url: Some(hint.clone()),
                    },
                )
            } else {
                (
                    vec![
                        NotificationAction::new(
                            ActionId::CopyInstall,
                            "Copy install command",
                            true,
                        ),
                        NotificationAction::new(
                            ActionId::OpenWebsite,
                            "Open installation guide",
                            false,
                        ),
                        suppress,
                    ],
                    MissingDepPayload {
                        tool: "ripgrep".into(),
                        install_command: Some(hint.clone()),
                        url: Some(crate::optional_tools::RIPGREP_URL.into()),
                    },
                )
            };
            (
                "dep:ripgrep".to_owned(),
                "ripgrep is not installed".to_owned(),
                format!(
                    "ripgrep is not installed; the grep tool will use a slower fallback.\n\n\
                     Install: {hint}"
                ),
                actions,
                payload,
            )
        }
        "tavily" => (
            "dep:tavily".to_owned(),
            "Web search disabled".to_owned(),
            "Add a Tavily API key to enable web search.".to_owned(),
            vec![
                NotificationAction::new(ActionId::EnterApiKey, "Enter API key", true),
                NotificationAction::new(ActionId::OpenWebsite, "Open tavily.com", false),
                suppress,
            ],
            MissingDepPayload {
                tool: "tavily".into(),
                install_command: None,
                url: Some("https://tavily.com".into()),
            },
        ),
        other => {
            tracing::warn!("No install hint configured for tool '{other}'");
            (
                format!("dep:{other}"),
                format!("{other} is not installed"),
                format!("{other} is not installed."),
                vec![NotificationAction::new(
                    ActionId::Suppress,
                    "Don't show notification again",
                    true,
                )],
                MissingDepPayload { tool: other.to_owned(), install_command: None, url: None },
            )
        }
    };
    PendingNotification { key, title, body, actions, payload: Payload::MissingDep(payload) }
}

/// Python's `YOLO_WARNING_KEY`.
pub const YOLO_WARNING_KEY: &str = "yolo";
/// Python's `COLD_CACHE_WARNING_KEY`.
pub const COLD_CACHE_WARNING_KEY: &str = "cold-cache";

/// Python's `WARNING_TOGGLES`: warning keys and their labels in the
/// notification center's settings (checked: shown).
pub const WARNING_TOGGLES: [(&str, &str); 4] = [
    ("cold-cache", "Warn before expensive cold prompt-cache turns"),
    ("ripgrep", "Warn when ripgrep is not installed"),
    ("tavily", "Warn when TAVILY_API_KEY is not set (web search)"),
    ("yolo", "Warn when YOLO mode is active (no approval review)"),
];

/// Python's `suppress_warning_reason`: adds `key` to `[warnings].suppress`
/// of `config.toml` (a non-list `suppress` is replaced); `Err` names the
/// cause.
///
/// # Errors
///
/// An unreadable or malformed file, or a non-table `[warnings]`.
pub fn suppress_warning(path: &std::path::Path, key: &str) -> Result<(), String> {
    let shown = path.display();
    let mut doc = read_config(path)?;
    let warnings =
        doc.entry("warnings").or_insert_with(|| toml_edit::Item::Table(toml_edit::Table::new()));
    let Some(table) = warnings.as_table_like_mut() else {
        tracing::warn!("[warnings] in {shown} should be a table");
        return Err(format!("[warnings] in {shown} is not a table"));
    };
    let mut list =
        table.get("suppress").and_then(toml_edit::Item::as_array).cloned().unwrap_or_default();
    if !list.iter().any(|v| v.as_str() == Some(key)) {
        list.push(key);
    }
    table.insert("suppress", toml_edit::value(list));
    write_config(path, &doc)
}

/// Python's `unsuppress_warning`: removes `key` from `[warnings].suppress`;
/// a missing file, a non-list `suppress` or an absent key is success.
///
/// # Errors
///
/// An unreadable or malformed file, or a non-table `[warnings]`.
pub fn unsuppress_warning(path: &std::path::Path, key: &str) -> Result<(), String> {
    if !path.exists() {
        return Ok(());
    }
    let shown = path.display();
    let mut doc = read_config(path)?;
    let Some(warnings) = doc.get_mut("warnings") else {
        return Ok(());
    };
    let Some(table) = warnings.as_table_like_mut() else {
        return Err(format!("[warnings] in {shown} is not a table"));
    };
    let Some(mut list) = table.get("suppress").and_then(toml_edit::Item::as_array).cloned() else {
        return Ok(());
    };
    let before = list.len();
    list.retain(|v| v.as_str() != Some(key));
    if list.len() == before {
        return Ok(());
    }
    // A fresh array, as Python's `tomli_w` writes it.
    let list: toml_edit::Array = list
        .iter()
        .cloned()
        .map(|mut v| {
            v.decor_mut().clear();
            v
        })
        .collect();
    table.insert("suppress", toml_edit::value(list));
    write_config(path, &doc)
}

fn read_config(path: &std::path::Path) -> Result<toml_edit::DocumentMut, String> {
    let shown = path.display();
    let text = if path.exists() {
        let bytes = std::fs::read(path).map_err(|_| format!("{shown} could not be written"))?;
        String::from_utf8(bytes).map_err(|_| format!("{shown} is not UTF-8 encoded"))?
    } else {
        String::new()
    };
    text.parse().map_err(|_| format!("{shown} is not valid TOML"))
}

/// Python's temp-file write and rename.
fn write_config(path: &std::path::Path, doc: &toml_edit::DocumentMut) -> Result<(), String> {
    let failed = || format!("{} could not be written", path.display());
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|_| failed())?;
    }
    let tmp = path.with_extension("toml.tmp");
    if std::fs::write(&tmp, doc.to_string()).and_then(|()| std::fs::rename(&tmp, path)).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return Err(failed());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn registry_replaces_in_place_and_tracks_toasts() {
        let mut registry = NotificationRegistry::default();
        let env = Env::default();
        registry.add(build_missing_tool_notification("tavily", &env));
        registry.add(build_missing_tool_notification("ripgrep", &env));
        registry.bind_toast("dep:tavily", 7);
        assert!(registry.is_actionable_toast(7));
        registry.add(build_missing_tool_notification("tavily", &env));
        assert!(!registry.is_actionable_toast(7));
        let keys: Vec<String> = registry.list_all().into_iter().map(|n| n.key).collect();
        assert_eq!(keys, ["dep:tavily", "dep:ripgrep"]);
        assert!(registry.remove("dep:tavily").is_some());
        assert_eq!(registry.len(), 1);
        assert!(
            PendingNotification::new("", "t", "b", vec![], registry.list_all()[0].payload.clone())
                .is_err()
        );
    }

    #[test]
    fn suppress_and_unsuppress_edit_the_list() {
        let dir = std::env::temp_dir().join(format!("dcode-suppress-{}", std::process::id()));
        let path = dir.join("config.toml");
        let _ = std::fs::remove_dir_all(&dir);
        suppress_warning(&path, "ripgrep").unwrap();
        suppress_warning(&path, "ripgrep").unwrap();
        suppress_warning(&path, "yolo").unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains(r#"suppress = ["ripgrep", "yolo"]"#), "{text}");
        unsuppress_warning(&path, "ripgrep").unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains(r#"suppress = ["yolo"]"#), "{text}");
        std::fs::write(&path, "warnings = 1\n").unwrap();
        assert!(suppress_warning(&path, "x").unwrap_err().contains("is not a table"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
