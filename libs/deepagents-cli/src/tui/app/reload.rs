//! `/reload` and `/restart`, Python's `_run_reload_unlocked` and
//! `_handle_restart_command`.

use super::{App, Effect, Entry, Severity};

/// What `/reload` or `/restart` refreshed, for the report.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReloadReport {
    /// The managed-policy block notice; the reload kept the old settings.
    pub blocked: Option<String>,
    /// Python's `reload_from_environment` change list.
    pub changes: Vec<String>,
    /// Skills `(added, removed)` by re-discovery (`/reload` only).
    pub skills: Option<(Vec<String>, Vec<String>)>,
    /// The plugin part of the report (`/reload` only).
    pub plugin_report: Option<String>,
    /// The agent rebuild: `Ok`, or why it failed (`None`: not attempted).
    pub restarted: Option<Result<(), String>>,
    /// `--no-mcp`.
    pub mcp_disabled: bool,
    /// The MCP servers after the restart (`None`: the refresh failed).
    pub mcp_servers: Option<Vec<crate::mcp::tools::McpServerInfo>>,
    /// Why the MCP refresh failed.
    pub mcp_error: Option<String>,
    /// The refreshed theme registry and the saved theme preference.
    pub themes: Option<(crate::configuration::ThemeRegistry, String)>,
}

/// The reload state of the app.
#[derive(Debug, Default)]
pub(super) struct ReloadState {
    /// Python's `_reloading`.
    pub reloading: bool,
    /// Python's restart task in flight.
    pub restarting: bool,
    /// Python's `_restart_requested_during_reload`.
    pub restart_requested: bool,
    /// The transient "Restarting server..." row.
    pub transient: Option<usize>,
}

const RESTARTING: &str = "Restarting server...";

impl App {
    /// Whether `/reload` or `/restart` holds the session (submissions wait).
    pub(super) fn reload_busy(&self) -> bool {
        self.reload.reloading || self.reload.restarting
    }

    /// `/reload`: Python's `_schedule_reload`.
    pub(super) fn reload_command(&mut self, command: &str) -> Vec<Effect> {
        self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
        if self.reload.reloading {
            self.notify("Reload already in progress.", Severity::Information, 3);
            return Vec::new();
        }
        self.reload.reloading = true;
        vec![Effect::Reload { restart: false }]
    }

    /// `/restart`: Python's `_handle_restart_command`.
    pub(super) fn restart_command(&mut self, command: &str) -> Vec<Effect> {
        self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
        if self.reload.reloading {
            self.reload.restart_requested = true;
            self.mount(Entry::App("Reload already in progress; server restart requested.".into()));
            return Vec::new();
        }
        if self.reload.restarting {
            self.mount(Entry::App(
                "A server restart is already in progress. Queued prompts will be sent once it \
                 finishes."
                    .into(),
            ));
            return Vec::new();
        }
        self.start_restart(false)
    }

    /// Python's `_run_restart_command`: cancels in-flight work, drops the
    /// queue (unless `preserve_queue`) and respawns.
    pub(super) fn start_restart(&mut self, preserve_queue: bool) -> Vec<Effect> {
        let preserved = if preserve_queue { std::mem::take(&mut self.queued) } else { Vec::new() };
        self.queued.clear();
        let mut effects = Vec::new();
        if self.agent_running {
            effects.extend(self.cancel_turn());
        }
        self.queued = preserved;
        self.reload.restarting = true;
        let index = self.mount(Entry::App(RESTARTING.into()));
        self.reload.transient = Some(index);
        effects.push(Effect::Reload { restart: true });
        effects
    }

    fn remove_transient(&mut self) {
        if let Some(index) = self.reload.transient.take()
            && matches!(self.entries.get(index), Some(Entry::App(text)) if text == RESTARTING)
        {
            self.entries.remove(index);
            if index < self.entry_times.len() {
                self.entry_times.remove(index);
            }
        }
    }

    /// The `/reload` or `/restart` result.
    pub(super) fn on_reloaded(&mut self, restart: bool, report: ReloadReport) -> Vec<Effect> {
        let mut effects =
            if restart { self.finish_restart(report) } else { self.finish_reload(report) };
        effects.push(Effect::SyncStatusModel);
        effects.extend(self.drain_queue());
        effects
    }

    fn finish_restart(&mut self, report: ReloadReport) -> Vec<Effect> {
        self.reload.restarting = false;
        self.remove_transient();
        if let Some(blocked) = report.blocked {
            self.mount(Entry::Error(blocked));
            self.mount(Entry::App(
                "Configuration reload failed. Fix the configuration, then run `/restart` again."
                    .into(),
            ));
            return Vec::new();
        }
        if let Some(servers) = report.mcp_servers {
            self.config.mcp_servers = servers;
        }
        match report.restarted {
            Some(Ok(())) => self.mount(Entry::App("Restart complete.".into())),
            _ => self
                .mount(Entry::App("Restart did not complete. Run `/restart` to try again.".into())),
        };
        Vec::new()
    }

    fn finish_reload(&mut self, report: ReloadReport) -> Vec<Effect> {
        self.reload.reloading = false;
        // The reload's own restart satisfies a `/restart` sent meanwhile.
        let restart_requested =
            std::mem::take(&mut self.reload.restart_requested) && report.restarted.is_none();
        if let Some(blocked) = report.blocked {
            self.mount(Entry::Error(blocked));
            return if restart_requested { self.start_restart(true) } else { Vec::new() };
        }
        let mut text = if report.changes.is_empty() {
            "Configuration reloaded.".to_owned()
        } else {
            let lines: Vec<String> = report.changes.iter().map(|c| format!("  - {c}")).collect();
            format!("Configuration reloaded. Changes:\n{}", lines.join("\n"))
        };
        text.push_str("\nModel config caches cleared.");
        text.push_str("\nTheme registry reloaded.");
        if let Some(label) = self.reload_theme_from(report.themes.clone()) {
            text.push_str(&format!("\nSwitched theme to {label}."));
        }
        match &report.skills {
            None => text.push_str(
                "\nSkill re-discovery failed; /skill: autocomplete left as-is. The agent's skill \
                 list may differ.",
            ),
            Some((added, removed)) if !added.is_empty() || !removed.is_empty() => {
                let mut lines = Vec::new();
                if !added.is_empty() {
                    lines.push(format!("  - Added: {}", added.join(", ")));
                }
                if !removed.is_empty() {
                    lines.push(format!("  - Removed: {}", removed.join(", ")));
                }
                text.push_str(&format!("\nSkills updated:\n{}", lines.join("\n")));
            }
            Some(_) => {}
        }
        if !self.skill_trust_denied.is_empty() {
            self.skill_trust_denied.clear();
            text.push_str("\nSkill trust denials cleared; you'll be asked again.");
        }
        let mut server_fresh = false;
        match &report.plugin_report {
            None => text.push_str("\nCouldn't read plugin state; run /reload to be safe."),
            Some(plugins) => {
                text.push_str(plugins);
                match &report.restarted {
                    Some(Ok(())) => {
                        server_fresh = true;
                        text.push_str("\nAgent server restarted.");
                        if report.mcp_disabled {
                            text.push_str(
                                "\nMCP is disabled for this session (--no-mcp); no servers were \
                                 loaded.",
                            );
                        } else {
                            if report.mcp_servers.is_some() {
                                text.push_str("\nMCP configuration re-read (including .mcp.json).");
                            }
                            let arrow = if self.glyphs.ascii { "->" } else { "\u{2192}" };
                            let changes = crate::reload::format_mcp_server_changes(
                                Some(&self.config.mcp_servers),
                                report.mcp_servers.as_deref(),
                                report.mcp_error.as_deref(),
                                arrow,
                            );
                            text.push_str(&format!("\n{changes}"));
                        }
                    }
                    _ => {
                        text.push_str("\nAgent server was not restarted; plugin MCP may be stale.")
                    }
                }
            }
        }
        if !server_fresh {
            text.push_str("\nThe agent keeps its current skills until its server restarts.");
        }
        if let Some(servers) = report.mcp_servers {
            self.config.mcp_servers = servers;
        }
        self.mount(Entry::App(text));
        if restart_requested { self.start_restart(true) } else { Vec::new() }
    }
}
