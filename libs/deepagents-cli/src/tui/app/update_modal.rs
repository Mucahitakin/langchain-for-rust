//! The in-session update flow: Python's `_check_for_updates_impl`,
//! `_open_update_available_modal`, `_handle_update_action`,
//! `UpdateAvailableScreen` and `UpdateProgressScreen`.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{App, Effect, Entry, Modal, Severity};
use crate::notifications::{
    ActionId, NotificationAction, Payload, PendingNotification, UpdateAvailablePayload,
};

/// Python's `CHANGELOG_URL`.
pub const CHANGELOG_URL: &str =
    "https://github.com/langchain-ai/deepagents/blob/main/libs/code/CHANGELOG.md";

/// Python's `_UPDATE_RECHECK_INTERVAL_SECONDS`.
pub const UPDATE_RECHECK_INTERVAL: Duration = Duration::from_secs(60 * 60);

/// The registry key of the update entry.
pub const UPDATE_NOTIFICATION_KEY: &str = "update:available";

/// Lines of output the progress modal keeps (Python's `tail_limit`).
const TAIL_LIMIT: usize = 30;

/// Python's debug-mode mock install steps (`_run_debug_update_install`).
pub fn debug_install_steps(latest: &str) -> Vec<(String, u64)> {
    [
        ("Debug mode: no package manager command was started.", 300),
        ("", 800),
        ("Looking up compatible build tags...", 200),
        ("Downloading wheel metadata...", 500),
        ("Downloading deepagents_code-9.9.9-py3-none-any.whl...", 200),
        ("Downloading dependency metadata...", 200),
        ("Unpacking wheel...", 900),
        ("Checking installed entry points...", 200),
        ("Removing previous console script...", 200),
        ("Installing files...", 700),
        ("Writing dist-info metadata...", 200),
        ("Rebuilding executable shims...", 200),
        ("Validating import metadata...", 200),
        ("Verifying console script...", 400),
        ("Cleaning temporary build directory...", 200),
        ("Recording update receipt...", 200),
        ("Update complete.", 200),
    ]
    .into_iter()
    .map(|(line, ms)| {
        let line = if line.is_empty() {
            format!("Resolving deepagents-code v{latest}...")
        } else {
            line.to_owned()
        };
        (line, ms)
    })
    .collect()
}

/// What one background check found (Python's phase 1 and the facts phase
/// 2 reads).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateCheck {
    /// The latest release.
    pub latest: String,
    /// It is newer than what is installed.
    pub available: bool,
    /// `[update].auto_update` is on.
    pub auto_update: bool,
    /// Python's `should_notify_update`.
    pub should_notify: bool,
    /// Python's `_format_update_summary` (trailing space included).
    pub summary: String,
    /// The installed version.
    pub installed: String,
    /// Python's `installed_days_old()` when an update is available.
    pub installed_days_old: Option<i64>,
    /// Python's `format_release_age_parenthetical`.
    pub release_age: String,
    /// Python's `format_installed_age_suffix`.
    pub installed_age: String,
    /// Python's `upgrade_command(...)` for this release.
    pub upgrade_cmd: String,
}

/// Python's `_format_update_summary`.
pub fn format_update_summary(
    latest: &str,
    installed: &str,
    release_age: &str,
    installed_age: &str,
) -> String {
    format!(
        "Update available: v{latest}{release_age}. Currently installed: {installed}{installed_age}. "
    )
}

/// Python's `_build_update_notification`.
pub fn build_update_notification(check: &UpdateCheck) -> PendingNotification {
    let latest = &check.latest;
    PendingNotification {
        key: UPDATE_NOTIFICATION_KEY.into(),
        title: "Update available".into(),
        body: format!(
            "v{latest} is available{}.\nCurrently installed: {}{}.\nYour session will not be \
             interrupted.",
            check.release_age, check.installed, check.installed_age
        ),
        actions: vec![
            NotificationAction {
                action_id: ActionId::Install,
                label: "Install now".into(),
                primary: true,
            },
            NotificationAction {
                action_id: ActionId::SkipOnce,
                label: "Remind me next launch".into(),
                primary: false,
            },
            NotificationAction {
                action_id: ActionId::SkipVersion,
                label: "Skip this version".into(),
                primary: false,
            },
        ],
        payload: Payload::UpdateAvailable(UpdateAvailablePayload {
            latest: latest.clone(),
            upgrade_cmd: check.upgrade_cmd.clone(),
        }),
    }
}

/// One step of an in-session install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateInstallEvent {
    /// Another session holds the update lock.
    Busy,
    /// The lock is held and the log path chosen.
    Started {
        /// The registry key.
        key: String,
        /// The version installed.
        latest: String,
        /// The upgrade command.
        command: String,
        /// The log file.
        log_path: PathBuf,
    },
    /// A line of output.
    Line(String),
    /// The install ended.
    Finished {
        /// It succeeded.
        success: bool,
        /// The command output.
        output: String,
        /// Python's debug-mode mock.
        mock: bool,
    },
}

/// Python's `UpdateAvailableScreen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateAvailableModal {
    /// The entry shown.
    pub entry: PendingNotification,
    /// The cursor: 0 is "View changelog", then one row per action.
    pub selected: usize,
}

impl UpdateAvailableModal {
    fn new(entry: PendingNotification) -> Self {
        let selected = entry
            .actions
            .iter()
            .position(|a| a.primary)
            .map_or(usize::from(!entry.actions.is_empty()), |i| i + 1);
        Self { entry, selected }
    }

    fn rows(&self) -> usize {
        self.entry.actions.len() + 1
    }
}

/// Python's `UpdateProgressScreen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateProgress {
    /// The registry key of the entry being installed.
    pub key: String,
    /// The version installed.
    pub latest: String,
    /// The upgrade command.
    pub command: String,
    /// The log file.
    pub log_path: PathBuf,
    /// The output tail.
    pub tail: VecDeque<String>,
    /// Details are shown.
    pub details_visible: bool,
    /// The command finished.
    pub done: bool,
    /// The status line.
    pub status: String,
    /// The glyph shown in place of the spinner once done.
    pub done_glyph: Option<&'static str>,
    /// What `c` copies in a warning state.
    pub copy_text: Option<String>,
    /// Its name.
    pub copy_label: String,
    /// The modal is on screen (Python pushes it only over no other modal).
    pub visible: bool,
}

impl UpdateProgress {
    fn append_line(&mut self, line: String) {
        if self.tail.len() == TAIL_LIMIT {
            self.tail.pop_front();
        }
        self.tail.push_back(line);
    }

    fn mark_success(&mut self, glyphs: &crate::tui::glyphs::TuiGlyphs) {
        self.done = true;
        self.done_glyph = Some(glyphs.checkmark);
        self.status = format!("Update complete. Quit and relaunch dcode to use v{}.", self.latest);
    }

    fn mark_failure(&mut self, command: &str, glyphs: &crate::tui::glyphs::TuiGlyphs) {
        self.done = true;
        self.done_glyph = Some(glyphs.error);
        self.status = format!("Update failed. Try manually: {command}");
        self.details_visible = true;
    }

    /// Python's `_help_text`.
    pub fn help(&self, glyphs: &crate::tui::glyphs::TuiGlyphs) -> String {
        let details = if self.details_visible { "Hide details" } else { "Show details" };
        let close = if self.done { "Esc close" } else { "Esc close when complete" };
        let mut parts = vec![format!("d {details}"), close.to_owned()];
        if self.copy_text.is_some() {
            parts.insert(1, format!("c copy {}", self.copy_label));
        } else if self.details_visible {
            parts.insert(1, "c copy log path".into());
        }
        if self.done {
            parts.push("q quit".into());
        }
        parts.join(&format!(" {} ", glyphs.bullet))
    }
}

/// Python's `_truncate`.
fn truncate(text: &str, limit: usize, ellipsis: &str) -> String {
    let text = text.trim();
    if text.chars().count() <= limit {
        return text.to_owned();
    }
    let keep = limit.saturating_sub(ellipsis.chars().count());
    let head: String = text.chars().take(keep).collect();
    format!("{}{ellipsis}", head.trim_end())
}

impl App {
    /// The periodic recheck when it is due (Python's `set_interval`).
    pub fn due_effects(&mut self) -> Vec<Effect> {
        let mut effects = self.due_mcp_login();
        effects.extend(self.due_cache_effects());
        if let Some(at) = self.next_update_check
            && self.now >= at
        {
            self.next_update_check = Some(self.now + UPDATE_RECHECK_INTERVAL);
            effects.push(Effect::CheckForUpdates { periodic: true });
        }
        effects
    }

    /// Starts the checks at launch: the first now, then hourly.
    pub(super) fn schedule_update_checks(&mut self, now: Instant) -> Effect {
        self.next_update_check = Some(now + UPDATE_RECHECK_INTERVAL);
        Effect::CheckForUpdates { periodic: false }
    }

    /// Python's `_mount_update_message` + record: one message per version.
    fn surface_update_message(&mut self, latest: &str, message: String) -> Vec<Effect> {
        if !self.update_message_versions.insert(latest.to_owned()) {
            return Vec::new();
        }
        self.mount(Entry::App(message));
        vec![Effect::MarkUpdateNotified(latest.to_owned())]
    }

    /// Python's phase 2 of `_check_for_updates_impl`.
    pub(super) fn on_update_checked(
        &mut self,
        check: Option<UpdateCheck>,
        periodic: bool,
    ) -> Vec<Effect> {
        // PyPI unreachable: keep the last known result.
        let Some(check) = check else { return Vec::new() };
        self.refresh_stale_install_header(check.installed_days_old, check.available);
        if !check.available {
            self.update_available = None;
            return Vec::new();
        }
        self.update_available = Some(check.latest.clone());
        if !check.should_notify {
            return Vec::new();
        }
        if check.auto_update {
            let message = format!(
                "{}Quit and relaunch dcode to install the update automatically.",
                check.summary
            );
            return self.surface_update_message(&check.latest, message);
        }
        let notification = build_update_notification(&check);
        if periodic {
            self.notices.add(notification);
            self.refresh_open_center();
            let message =
                format!("{}Run /update, or press ctrl+n to review install options.", check.summary);
            return self.surface_update_message(&check.latest, message);
        }
        // No toast: the modal is the update's UI, and ctrl+n reaches it.
        self.notices.add(notification.clone());
        self.refresh_open_center();
        let mut effects = vec![Effect::MarkUpdateNotified(check.latest.clone())];
        effects.extend(self.open_update_available_modal(notification));
        effects
    }

    /// Python's `_refresh_stale_install_header`.
    pub(super) fn refresh_stale_install_header(
        &mut self,
        days: Option<i64>,
        update_available: bool,
    ) {
        if update_available && days.is_none() {
            tracing::debug!(
                "Installed version age unknown; leaving the stale-install header as is"
            );
            return;
        }
        let stale = update_available
            && days.is_some_and(|d| d >= crate::update::INSTALLED_STALE_NOTICE_DAYS);
        self.header.installation_stale = stale;
        // Another writer taking the subtitle ends our ownership of it.
        if self.header.stale_sub_title.as_ref() != Some(&self.header.sub_title) {
            self.header.stale_sub_title = None;
        }
        let owned = self.header.stale_sub_title.is_some();
        match days {
            Some(days)
                if stale && (owned || self.header.sub_title == self.header.base_sub_title) =>
            {
                let text = stale_install_sub_title(days);
                self.header.sub_title.clone_from(&text);
                self.header.stale_sub_title = Some(text);
            }
            _ if !stale && owned => {
                self.header.sub_title = self.header.base_sub_title.clone();
                self.header.stale_sub_title = None;
            }
            _ => {}
        }
    }

    /// Python's `_header_should_display`.
    pub fn header_visible(&self) -> bool {
        self.config.show_header || self.header.installation_stale
    }

    /// Python's `_open_update_available_modal`.
    fn open_update_available_modal(&mut self, entry: PendingNotification) -> Vec<Effect> {
        if self.modal.is_some() || self.auth_prompt.is_some() || self.progress_visible() {
            self.notify(
                "Update available. Your session will not be interrupted. Press ctrl+n to review \
                 it.",
                Severity::Information,
                8,
            );
            return Vec::new();
        }
        // Python's `clear_notifications`: the entries stay in the registry.
        for id in self.toasts.iter().map(|t| t.id).collect::<Vec<_>>() {
            self.notices.unbind_toast(id);
        }
        self.toasts.clear();
        self.modal = Some(Modal::UpdateAvailable(UpdateAvailableModal::new(entry)));
        Vec::new()
    }

    fn progress_visible(&self) -> bool {
        self.update_progress.as_ref().is_some_and(|p| p.visible)
    }

    /// `UpdateAvailableScreen` keys.
    pub(super) fn update_available_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(Modal::UpdateAvailable(modal)) = &mut self.modal else { return Vec::new() };
        let rows = modal.rows();
        match key.code {
            KeyCode::Esc => {
                self.modal = None;
            }
            KeyCode::Up | KeyCode::BackTab | KeyCode::Char('k') => {
                modal.selected = (modal.selected + rows - 1) % rows;
            }
            KeyCode::Down | KeyCode::Tab | KeyCode::Char('j') => {
                modal.selected = (modal.selected + 1) % rows;
            }
            KeyCode::Enter => {
                if modal.selected == 0 {
                    // Python's `_open_changelog`: the modal stays open.
                    return vec![Effect::OpenUrl { url: CHANGELOG_URL.into(), opened: None }];
                }
                let Some(action) = modal.entry.actions.get(modal.selected - 1) else {
                    self.modal = None;
                    return Vec::new();
                };
                let (key, action) = (modal.entry.key.clone(), action.action_id);
                self.modal = None;
                return self.dispatch_notification_action(&key, action);
            }
            _ => {}
        }
        Vec::new()
    }

    /// Python's `_handle_update_action`.
    pub(super) fn update_action(
        &mut self,
        entry: &PendingNotification,
        payload: &UpdateAvailablePayload,
        action: ActionId,
    ) -> Vec<Effect> {
        match action {
            ActionId::Install => {
                if self.update_install_running {
                    self.notify("Update already running.", Severity::Information, 4);
                    return Vec::new();
                }
                vec![Effect::InstallUpdate {
                    key: entry.key.clone(),
                    latest: payload.latest.clone(),
                    command: payload.upgrade_cmd.clone(),
                }]
            }
            ActionId::SkipVersion => {
                self.notices.remove(&entry.key);
                self.notify(format!("Skipped v{}.", payload.latest), Severity::Information, 4);
                self.refresh_open_center();
                vec![Effect::MarkUpdateNotified(payload.latest.clone())]
            }
            ActionId::SkipOnce => {
                self.notices.remove(&entry.key);
                self.notify("We'll remind you next launch.", Severity::Information, 4);
                self.refresh_open_center();
                vec![Effect::ClearUpdateNotified]
            }
            other => {
                tracing::warn!(
                    "Unknown action_id {:?} for UpdateAvailablePayload entry {}",
                    other.as_str(),
                    entry.key
                );
                Vec::new()
            }
        }
    }

    /// The install's progress.
    pub(super) fn on_update_install(&mut self, event: UpdateInstallEvent) -> Vec<Effect> {
        let glyphs = self.glyphs;
        match event {
            UpdateInstallEvent::Busy => self.notify(
                crate::tui::update_cmd::CONCURRENT_UPDATE_MESSAGE,
                Severity::Information,
                6,
            ),
            UpdateInstallEvent::Started { key, latest, command, log_path } => {
                self.update_install_running = true;
                let visible =
                    self.modal.is_none() && self.auth_prompt.is_none() && !self.progress_visible();
                if !visible {
                    self.notify(
                        format!("Updating to v{latest}... Logs: {}", log_path.display()),
                        Severity::Information,
                        8,
                    );
                }
                self.update_progress = Some(UpdateProgress {
                    key,
                    status: format!("Installing v{latest}..."),
                    latest,
                    command,
                    log_path,
                    tail: VecDeque::new(),
                    details_visible: false,
                    done: false,
                    done_glyph: None,
                    copy_text: None,
                    copy_label: "log path".into(),
                    visible,
                });
            }
            UpdateInstallEvent::Line(line) => {
                if let Some(progress) = &mut self.update_progress {
                    progress.append_line(line);
                }
            }
            UpdateInstallEvent::Finished { success, output, mock } => {
                self.update_install_running = false;
                let Some(progress) = &mut self.update_progress else { return Vec::new() };
                let (key, latest, command, visible) = (
                    progress.key.clone(),
                    progress.latest.clone(),
                    progress.command.clone(),
                    progress.visible,
                );
                if success {
                    progress.mark_success(&glyphs);
                    self.notices.remove(&key);
                    self.refresh_open_center();
                    if visible {
                        return Vec::new();
                    }
                    let text = if mock {
                        "Mock update complete (debug mode).".to_owned()
                    } else {
                        format!(
                            "Updated to v{latest}. Quit and relaunch dcode to use the new version."
                        )
                    };
                    let seconds = if mock { 5 } else { 10 };
                    self.notify(text, Severity::Information, seconds);
                    return Vec::new();
                }
                progress.mark_failure(&command, &glyphs);
                self.notices.remove(&key);
                self.refresh_open_center();
                tracing::warn!("Auto-upgrade failed for v{latest}. Output:\n{output}");
                let snippet = if output.is_empty() {
                    String::new()
                } else {
                    truncate(&output, 160, glyphs.ellipsis)
                };
                let mut message = format!("Auto-update failed. Run manually: {command}");
                if !snippet.is_empty() {
                    message = format!("{message}\n{snippet}");
                }
                self.notify(message, Severity::Warning, 15);
            }
        }
        Vec::new()
    }

    /// `UpdateProgressScreen` keys.
    pub(super) fn update_progress_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(progress) = &mut self.update_progress else { return Vec::new() };
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            return Vec::new();
        }
        match key.code {
            KeyCode::Char('d') => progress.details_visible = !progress.details_visible,
            KeyCode::Char('c') => {
                let (text, label) = match &progress.copy_text {
                    Some(text) => (text.clone(), progress.copy_label.clone()),
                    None if progress.details_visible => {
                        (progress.log_path.display().to_string(), "log path".to_owned())
                    }
                    None => return Vec::new(),
                };
                if text.is_empty() {
                    return Vec::new();
                }
                self.notify(format!("Copied {label}."), Severity::Information, 3);
                return vec![Effect::Copy(text)];
            }
            KeyCode::Char('q') if progress.done => {
                self.exit = Some(0);
                return vec![Effect::Quit];
            }
            KeyCode::Esc if progress.done => self.update_progress = None,
            _ => {}
        }
        Vec::new()
    }

    /// Whether the progress modal takes the keys.
    pub(super) fn update_progress_has_focus(&self) -> bool {
        self.progress_visible()
    }
}

/// Python's `_stale_install_sub_title`.
pub fn stale_install_sub_title(days: i64) -> String {
    let unit = if days == 1 { "day" } else { "days" };
    format!("Update available \u{2014} installed version is {days} {unit} old (run /update)")
}

/// Python's `_SANDBOX_DISPLAY_NAMES`, else the provider's `str.title()`.
pub fn sandbox_display_name(provider: &str) -> String {
    match provider {
        "agentcore" => "AgentCore".into(),
        "daytona" => "Daytona".into(),
        "langsmith" => "LangSmith".into(),
        "modal" => "Modal".into(),
        "openshell" => "OpenShell".into(),
        "runloop" => "Runloop".into(),
        other => {
            let mut out = String::new();
            let mut start = true;
            for c in other.chars() {
                if c.is_alphabetic() {
                    if start {
                        out.extend(c.to_uppercase())
                    } else {
                        out.extend(c.to_lowercase())
                    }
                    start = false;
                } else {
                    out.push(c);
                    start = true;
                }
            }
            out
        }
    }
}

/// Python's optional header bar (`_StaticHeader`): its title and subtitle.
#[derive(Debug, Clone, Default)]
pub struct HeaderState {
    /// Python's `App.title`.
    pub title: String,
    /// Python's `App.sub_title`.
    pub sub_title: String,
    /// Python's `_base_sub_title`.
    pub base_sub_title: String,
    /// Python's `_stale_header_sub_title`.
    pub stale_sub_title: Option<String>,
    /// Python's `_installation_stale`.
    pub installation_stale: bool,
}

impl HeaderState {
    /// Python's construction-time header: `Deep Agents`, the sandbox
    /// subtitle, and the stale-install banner for an install `stale_days`
    /// old (`Some` only when Python's `is_installation_stale()`).
    pub fn new(sandbox: Option<&str>, stale_days: Option<i64>) -> Self {
        let sub_title =
            sandbox.map(|s| format!("Sandbox: {}", sandbox_display_name(s))).unwrap_or_default();
        let mut header = Self {
            title: "Deep Agents".into(),
            base_sub_title: sub_title.clone(),
            sub_title,
            stale_sub_title: None,
            installation_stale: stale_days.is_some(),
        };
        if let Some(days) = stale_days {
            let text = stale_install_sub_title(days);
            header.sub_title.clone_from(&text);
            header.stale_sub_title = Some(text);
        }
        header
    }
}
