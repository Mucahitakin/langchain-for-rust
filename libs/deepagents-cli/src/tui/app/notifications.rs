//! The notification center, Python's `NotificationCenterScreen`,
//! `NotificationDetailScreen` and the app's `_open_notification_center` /
//! `_dispatch_notification_action`.

use std::collections::BTreeSet;

use crossterm::event::{KeyCode, KeyEvent};

use super::{App, Background, Effect, Modal, Severity};
use crate::notifications::{
    ActionId, MissingDepPayload, Payload, PendingNotification, WARNING_TOGGLES,
};

/// Python's `NotificationCenterScreen` with its stacked detail modal.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NotificationCenter {
    /// The snapshot shown.
    pub notifications: Vec<PendingNotification>,
    /// The row cursor; the last row is "Notification settings".
    pub selected: usize,
    /// The settings section is expanded (key focus on its checkboxes).
    pub expanded: bool,
    /// The focused checkbox while expanded.
    pub checkbox: usize,
    /// The suppressed warning keys; `None` until the preload lands.
    pub suppressed: Option<BTreeSet<String>>,
    /// An expand waiting on the preload.
    pub expand_pending: bool,
    /// The open `NotificationDetailScreen`: the entry and its cursor.
    pub detail: Option<(PendingNotification, usize)>,
}

impl NotificationCenter {
    fn rows(&self) -> usize {
        self.notifications.len() + 1
    }

    fn on_settings(&self) -> bool {
        self.selected == self.notifications.len()
    }

    /// Python's `_help_text`.
    pub fn help(&self, glyphs: &crate::tui::glyphs::TuiGlyphs) -> String {
        let nav = format!("{}/{} or Tab/Shift+Tab navigate", glyphs.arrow_up, glyphs.arrow_down);
        let b = glyphs.bullet;
        if self.expanded {
            format!("{nav} {b} Space/Enter toggle {b} Esc collapse")
        } else {
            format!("{nav} {b} Enter open {b} Esc close")
        }
    }

    /// Python's `NotificationDetailScreen` help line.
    pub fn detail_help(glyphs: &crate::tui::glyphs::TuiGlyphs) -> String {
        let b = glyphs.bullet;
        format!(
            "{}/{} or Tab/Shift+Tab navigate {b} Enter select {b} Esc back",
            glyphs.arrow_up, glyphs.arrow_down
        )
    }

    /// Python's `reload`: a fresh snapshot, the selection kept by key (or
    /// on the settings row), the suppressed keys reloaded.
    fn reload(&mut self, notifications: Vec<PendingNotification>) {
        let settings_selected = self.on_settings();
        let previous = self.notifications.get(self.selected).map(|n| n.key.clone());
        let selected = if settings_selected {
            notifications.len()
        } else if let Some(key) = previous {
            notifications.iter().position(|n| n.key == key).unwrap_or(if notifications.is_empty() {
                0
            } else {
                self.selected.min(notifications.len() - 1)
            })
        } else {
            0
        };
        self.notifications = notifications;
        self.selected = selected;
    }
}

/// The toast hint of Python's `_notify_actionable`.
const ACTION_HINT: &str = "Press ctrl+n to review and take action.";

impl App {
    /// Python's `_notify_actionable`: registers the entry and posts its
    /// toast, bound to the entry.
    pub fn notify_actionable(
        &mut self,
        notification: PendingNotification,
        severity: Severity,
        seconds: u64,
    ) {
        let text = format!("{}\n\n{ACTION_HINT}", notification.body);
        let key = notification.key.clone();
        let title = notification.title.clone();
        self.notices.add(notification);
        let id = self.notify_titled(Some(title), text, severity, seconds);
        self.notices.bind_toast(&key, id);
    }

    /// Python's `_check_optional_tools_background` toasts and the debug
    /// injection of `DEEPAGENTS_CODE_DEBUG_NOTIFICATIONS`, at mount.
    pub(crate) fn post_startup_notifications(&mut self) {
        for (is_error, text, seconds) in self.config.tool_toasts.clone() {
            let severity = if is_error { Severity::Error } else { Severity::Warning };
            self.notify(text, severity, seconds);
        }
        for notification in self.config.startup_notifications.clone() {
            self.notify_actionable(notification, Severity::Warning, 15);
        }
    }

    /// Python's `_open_notification_center` (`ctrl+n`, `/notifications`).
    pub(crate) fn open_notification_center(&mut self) -> Vec<Effect> {
        if self.modal.is_some() {
            self.notify(
                "Close the current dialog to view notifications.",
                Severity::Information,
                3,
            );
            return Vec::new();
        }
        // Python's `_dismiss_registered_toasts`.
        let bound: Vec<u64> = self
            .toasts
            .iter()
            .map(|t| t.id)
            .filter(|id| self.notices.is_actionable_toast(*id))
            .collect();
        self.toasts.retain(|t| !bound.contains(&t.id));
        for id in bound {
            self.notices.unbind_toast(id);
        }
        self.modal = Some(Modal::Notifications(NotificationCenter {
            notifications: self.notices.list_all(),
            ..NotificationCenter::default()
        }));
        vec![Effect::LoadSuppressedWarnings]
    }

    fn center(&mut self) -> Option<&mut NotificationCenter> {
        match &mut self.modal {
            Some(Modal::Notifications(center)) => Some(center),
            _ => None,
        }
    }

    /// The notification center's and its detail modal's keys.
    pub(crate) fn notification_center_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(center) = self.center() else {
            return Vec::new();
        };
        if let Some((entry, index)) = &mut center.detail {
            let count = entry.actions.len();
            match key.code {
                KeyCode::Up | KeyCode::Char('k') | KeyCode::BackTab if count > 0 => {
                    *index = (*index + count - 1) % count;
                }
                KeyCode::Down | KeyCode::Char('j') | KeyCode::Tab if count > 0 => {
                    *index = (*index + 1) % count;
                }
                KeyCode::Esc => center.detail = None,
                KeyCode::Enter => {
                    let chosen = entry.actions.get(*index).map(|a| a.action_id);
                    let entry = entry.clone();
                    center.detail = None;
                    return match chosen {
                        None => Vec::new(),
                        Some(ActionId::Suppress) => {
                            self.dispatch_notification_action(&entry.key, ActionId::Suppress)
                        }
                        Some(action) if action.in_place() => {
                            self.dispatch_notification_action(&entry.key, action)
                        }
                        Some(action) => {
                            self.modal = None;
                            self.dispatch_notification_action(&entry.key, action)
                        }
                    };
                }
                _ => {}
            }
            return Vec::new();
        }
        if center.expanded {
            let count = WARNING_TOGGLES.len();
            match key.code {
                KeyCode::Up | KeyCode::Char('k') | KeyCode::BackTab => {
                    center.checkbox = (center.checkbox + count - 1) % count;
                }
                KeyCode::Down | KeyCode::Char('j') | KeyCode::Tab => {
                    center.checkbox = (center.checkbox + 1) % count;
                }
                KeyCode::Esc => {
                    center.expanded = false;
                    center.checkbox = 0;
                }
                KeyCode::Enter | KeyCode::Char(' ') => {
                    let Some((warning, _)) = WARNING_TOGGLES.get(center.checkbox) else {
                        return Vec::new();
                    };
                    let suppressed = center.suppressed.get_or_insert_with(BTreeSet::new);
                    let enabled = suppressed.contains(*warning);
                    if enabled {
                        suppressed.remove(*warning);
                    } else {
                        suppressed.insert((*warning).to_owned());
                    }
                    return vec![Effect::SaveWarningToggle { key: (*warning).to_owned(), enabled }];
                }
                _ => {}
            }
            return Vec::new();
        }
        let rows = center.rows();
        match key.code {
            KeyCode::Up | KeyCode::Char('k') | KeyCode::BackTab => {
                center.selected = (center.selected + rows - 1) % rows;
            }
            KeyCode::Down | KeyCode::Char('j') | KeyCode::Tab => {
                center.selected = (center.selected + 1) % rows;
            }
            KeyCode::Esc => self.modal = None,
            KeyCode::Enter => {
                if center.on_settings() {
                    if center.suppressed.is_some() {
                        center.expanded = true;
                        center.checkbox = 0;
                    } else {
                        center.expand_pending = true;
                    }
                } else if let Some(entry) = center.notifications.get(center.selected).cloned() {
                    let primary = entry.actions.iter().position(|a| a.primary).unwrap_or(0);
                    center.detail = Some((entry, primary));
                }
            }
            _ => {}
        }
        Vec::new()
    }

    /// Python's `_dispatch_notification_action` and the payload handlers.
    pub(super) fn dispatch_notification_action(
        &mut self,
        key: &str,
        action: ActionId,
    ) -> Vec<Effect> {
        let Some(entry) = self.notices.get(key).cloned() else {
            return Vec::new();
        };
        match &entry.payload {
            Payload::MissingDep(payload) => self.missing_dep_action(&entry, payload, action),
            Payload::UpdateAvailable(payload) => self.update_action(&entry, payload, action),
        }
    }

    /// Python's `_handle_missing_dep_action`.
    fn missing_dep_action(
        &mut self,
        entry: &PendingNotification,
        payload: &MissingDepPayload,
        action: ActionId,
    ) -> Vec<Effect> {
        match action {
            ActionId::Suppress => {
                if self.config.debug_notifications {
                    self.notices.remove(&entry.key);
                    self.notify(
                        format!("Suppressed {} (debug mode; not persisted).", payload.tool),
                        Severity::Information,
                        4,
                    );
                    self.refresh_open_center();
                    return Vec::new();
                }
                vec![Effect::SuppressNotification {
                    key: entry.key.clone(),
                    tool: payload.tool.clone(),
                }]
            }
            ActionId::CopyInstall => {
                let Some(command) = payload.install_command.clone() else {
                    tracing::warn!(
                        "COPY_INSTALL action fired without install_command on '{}'",
                        entry.key
                    );
                    self.notify(
                        "No install command recorded for this notification.",
                        Severity::Warning,
                        6,
                    );
                    return Vec::new();
                };
                self.notify(format!("Copied: {command}"), Severity::Information, 4);
                vec![Effect::Copy(command)]
            }
            ActionId::OpenWebsite => {
                let Some(url) = payload.url.clone() else {
                    tracing::warn!("OPEN_WEBSITE action fired without url on '{}'", entry.key);
                    self.notify("No URL recorded for this notification.", Severity::Warning, 6);
                    return Vec::new();
                };
                vec![Effect::OpenUrl { opened: Some(format!("Opened {url}")), url }]
            }
            ActionId::EnterApiKey => {
                let env_var = crate::auth::SERVICE_API_KEY_ENV
                    .iter()
                    .find(|(service, _)| *service == payload.tool)
                    .map(|(_, var)| (*var).to_owned());
                let Some(env_var) = env_var else {
                    tracing::warn!(
                        "Unknown action_id 'enter_api_key' for MissingDepPayload entry {}",
                        entry.key
                    );
                    self.notify(
                        format!("No API-key entry is available for {}.", payload.tool),
                        Severity::Warning,
                        6,
                    );
                    return Vec::new();
                };
                self.open_service_key_prompt(&payload.tool, &env_var, entry.key.clone())
            }
            other => {
                tracing::warn!(
                    "Unknown action_id '{}' for MissingDepPayload entry {}",
                    other.as_str(),
                    entry.key
                );
                Vec::new()
            }
        }
    }

    /// Python's `_refresh_open_center`: reloads the center if it is open.
    pub(crate) fn refresh_open_center(&mut self) {
        let notifications = self.notices.list_all();
        if let Some(center) = self.center() {
            center.reload(notifications);
        }
    }

    /// The notification center's background results.
    pub(crate) fn on_notification_background(&mut self, message: Background) -> Vec<Effect> {
        match message {
            Background::SuppressedWarnings(result) => {
                let suppressed = result.unwrap_or_else(|error| {
                    tracing::warn!("Failed to read notification settings: {error}");
                    self.notify(
                        "Could not read notification preferences. Showing defaults.",
                        Severity::Warning,
                        6,
                    );
                    BTreeSet::new()
                });
                if let Some(center) = self.center() {
                    center.suppressed = Some(suppressed);
                    if std::mem::take(&mut center.expand_pending) {
                        center.expanded = true;
                        center.checkbox = 0;
                        center.selected = center.notifications.len();
                    }
                }
            }
            Background::WarningToggleSaved { key, enabled, ok } => {
                if !ok {
                    if let Some(center) = self.center()
                        && let Some(suppressed) = &mut center.suppressed
                    {
                        // Revert the checkbox.
                        if enabled {
                            suppressed.insert(key);
                        } else {
                            suppressed.remove(&key);
                        }
                    }
                    let path = self.config.config_display.clone();
                    self.notify(
                        format!(
                            "Could not save notification preference. Check file permissions for \
                             {path}."
                        ),
                        Severity::Warning,
                        6,
                    );
                }
            }
            Background::NotificationSuppressed { key, tool, result } => {
                match result {
                    Ok(()) => {
                        self.notices.remove(&key);
                        self.notify(
                            format!("Won't warn about {tool} again."),
                            Severity::Information,
                            4,
                        );
                    }
                    Err(_) => {
                        let path = self.config.config_display.clone();
                        self.notify(
                            format!(
                                "Could not save notification preference. Check file \
                                 permissions for {path}."
                            ),
                            Severity::Warning,
                            6,
                        );
                    }
                }
                // Python's `on_notification_suppress_requested`: the center
                // reloads, its preferences read again.
                self.refresh_open_center();
                if self.center().is_some() {
                    return vec![Effect::LoadSuppressedWarnings];
                }
            }
            Background::UrlOpened { url, opened, notice } => {
                if opened {
                    if let Some(notice) = notice {
                        self.notify(notice, Severity::Information, 3);
                    }
                } else {
                    self.notify(
                        format!(
                            "Could not open a browser. URL: {}",
                            crate::tui::text::strip_dangerous_unicode(&url)
                        ),
                        Severity::Warning,
                        8,
                    );
                }
            }
            _ => {}
        }
        Vec::new()
    }
}
