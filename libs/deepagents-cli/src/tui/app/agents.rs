//! `/agents`: Python's `AgentSelectorScreen`, `_show_agent_selector` and
//! `_switch_agent` (the in-process agent rebuild stands in for the server
//! restart).

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{App, Effect, Entry, Modal, Severity};

/// The open agent selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentPicker {
    /// Agent names, sorted.
    pub names: Vec<String>,
    /// The saved `[agents].default`.
    pub default: Option<String>,
    /// The highlighted row.
    pub index: usize,
    /// A transient help-line message and whether it is an error.
    pub notice: Option<(String, bool)>,
}

/// The result of the agent rebuild.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentSwitch {
    /// The agent switched to.
    pub name: String,
    /// The thread the session left.
    pub previous_thread: String,
    /// That thread had server output (Python's `_store_has_server_output`).
    pub had_output: bool,
    /// That thread has a checkpoint (Python's `thread_exists`).
    pub resumable: bool,
    /// The new agent's provider, model and context limit, or the error.
    pub result: Result<(String, String, Option<u64>), String>,
    /// `[agents].recent` was saved (always for a resume, which keeps it).
    pub saved: bool,
    /// The thread resumed under the agent (`None`: a new thread).
    pub resume: Option<String>,
}

impl AgentPicker {
    /// A row with Python's `(current)` / `(default)` markers.
    pub fn row(&self, name: &str, current: &str) -> String {
        let is_current = name == current;
        let is_default = self.default.as_deref() == Some(name);
        match (is_current, is_default) {
            (true, true) => format!("{name} (current, default)"),
            (true, false) => format!("{name} (current)"),
            (false, true) => format!("{name} (default)"),
            (false, false) => name.to_owned(),
        }
    }
}

impl App {
    /// `/agents`: loads the names and the saved default.
    pub(super) fn agents_command(&mut self) -> Vec<Effect> {
        vec![Effect::LoadAgents]
    }

    /// The agent names and default arrived: opens the selector.
    pub(super) fn on_agents(&mut self, names: Vec<String>, default: Option<String>) -> Vec<Effect> {
        let index = names.iter().position(|n| *n == self.config.assistant_id).unwrap_or(0);
        self.modal = Some(Modal::Agents(AgentPicker { names, default, index, notice: None }));
        Vec::new()
    }

    /// Selector keys.
    pub(super) fn agents_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(Modal::Agents(picker)) = &self.modal else { return Vec::new() };
        let mut picker = picker.clone();
        let count = picker.names.len();
        let up = key.code == KeyCode::Up
            || key.code == KeyCode::BackTab
            || (key.code == KeyCode::Tab && key.modifiers.contains(KeyModifiers::SHIFT));
        let down = !up && matches!(key.code, KeyCode::Down | KeyCode::Tab);
        if up || down {
            if count > 0 {
                picker.index = if up {
                    (picker.index + count - 1) % count
                } else {
                    (picker.index + 1) % count
                };
            }
            self.modal = Some(Modal::Agents(picker));
            return Vec::new();
        }
        match key.code {
            KeyCode::Esc => {
                self.modal = None;
                Vec::new()
            }
            KeyCode::Enter => {
                self.modal = None;
                match picker.names.get(picker.index).cloned() {
                    Some(name) if name != self.config.assistant_id => self.switch_agent(&name),
                    _ => Vec::new(),
                }
            }
            KeyCode::Char('s') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let Some(name) = picker.names.get(picker.index).cloned() else {
                    return Vec::new();
                };
                let target = (picker.default.as_deref() != Some(name.as_str())).then_some(name);
                self.modal = Some(Modal::Agents(picker));
                vec![Effect::SaveDefaultAgent(target)]
            }
            _ => {
                // The transient help message clears on the next key (Python
                // restores it after three seconds).
                picker.notice = None;
                self.modal = Some(Modal::Agents(picker));
                Vec::new()
            }
        }
    }

    /// The `[agents].default` write finished.
    pub(super) fn on_default_agent_saved(
        &mut self,
        target: Option<String>,
        ok: bool,
    ) -> Vec<Effect> {
        let Some(Modal::Agents(picker)) = &mut self.modal else { return Vec::new() };
        let notice = match (&target, ok) {
            (Some(name), true) => (format!("Default set to {name}"), false),
            (None, true) => ("Default cleared".to_owned(), false),
            (Some(_), false) => ("Failed to save default".to_owned(), true),
            (None, false) => ("Failed to clear default".to_owned(), true),
        };
        if ok {
            picker.default = target;
        }
        picker.notice = Some(notice);
        Vec::new()
    }

    /// Python's `_switch_agent` guards, then the swap.
    pub(super) fn switch_agent(&mut self, name: &str) -> Vec<Effect> {
        if name == self.config.assistant_id {
            return Vec::new();
        }
        if self.agent_running || self.shell_running {
            self.notify(
                "Cannot switch agents while a task is running. Interrupt or wait for it to \
                 finish first.",
                Severity::Warning,
                5,
            );
            return Vec::new();
        }
        if self.agent_switching {
            self.notify("Agent switch already in progress.", Severity::Warning, 5);
            return Vec::new();
        }
        if !self.agent_available(name) {
            self.notify(
                format!("Agent {} is no longer available.", crate::reload::py_str_repr(name)),
                Severity::Warning,
                5,
            );
            return Vec::new();
        }
        self.start_agent_swap(name, None)
    }

    fn agent_available(&self, name: &str) -> bool {
        self.config.agents_root.as_ref().is_some_and(|root| root.join(name).is_dir())
    }

    /// The UI teardown of Python's `_restart_server_for_owned_agent_swap`,
    /// then the rebuild; `resume` is the thread to resume under the agent.
    fn start_agent_swap(&mut self, name: &str, resume: Option<String>) -> Vec<Effect> {
        self.agent_switching = true;
        let had_output = self
            .entries
            .iter()
            .any(|e| matches!(e, Entry::Assistant { local_only: false, .. } | Entry::Tool(_)));
        let previous = self.thread_id.clone();
        self.queued.clear();
        self.clear_entries();
        self.tokens = 0;
        self.tokens_approximate = false;
        self.shell_messages.clear();
        self.cost.inflight = None;
        self.reset_thread_usage(0.0, false, None, 0.0);
        self.previous_thread = Some(previous.clone());
        self.thread_id = resume.clone().unwrap_or_else(crate::cli::generate_thread_id);
        let cause = if resume.is_some() {
            crate::hooks::models::SessionEndCause::Resume
        } else {
            crate::hooks::models::SessionEndCause::Other
        };
        vec![
            Effect::HookSessionEnd(cause, previous.clone()),
            self.load_thread_name(),
            Effect::SwitchAgent {
                name: name.to_owned(),
                previous_thread: previous,
                had_output,
                resume,
            },
        ]
    }

    /// The rebuild finished: Python's confirmation phase, or the rollback.
    pub(super) fn on_agent_switched(&mut self, switch: AgentSwitch) -> Vec<Effect> {
        match &switch.result {
            Err(error) => {
                self.agent_switching = false;
                // The identity and thread roll back, and the cwd a resume
                // moved to.
                self.thread_id.clone_from(&switch.previous_thread);
                self.mount(Entry::Error(format!("Server failed to start: {error}")));
                let mut effects = vec![self.load_thread_name()];
                if let Some(previous) = self.swap_previous_cwd.take() {
                    effects.push(Effect::SwitchCwd { target: previous, resume: None });
                }
                effects
            }
            Ok((provider, model, context_limit)) => {
                self.swap_previous_cwd = None;
                self.config.agent_dir =
                    self.config.agents_root.as_ref().map(|root| root.join(&switch.name));
                self.config.assistant_id.clone_from(&switch.name);
                self.provider.clone_from(provider);
                self.model.clone_from(model);
                self.context_limit = *context_limit;
                if let Some(thread) = switch.resume.clone() {
                    // Python loads the history before confirming.
                    self.pending_agent_switch = Some(switch);
                    return vec![Effect::SyncStatusModel, Effect::LoadThread(thread)];
                }
                let mut effects = vec![
                    Effect::HookSessionStart(crate::hooks::models::SessionStartCause::Clear),
                    Effect::SyncStatusModel,
                ];
                effects.extend(self.confirm_agent_switch(switch));
                effects
            }
        }
    }

    /// Python's confirmation: the message, the save warning, the
    /// previous-thread hint and the queue drain.
    pub(super) fn confirm_agent_switch(&mut self, switch: AgentSwitch) -> Vec<Effect> {
        self.agent_switching = false;
        let AgentSwitch { name, previous_thread, had_output, resumable, saved, resume, .. } =
            switch;
        let text = match &resume {
            None => format!("Switched to {name}. New thread started."),
            Some(thread) => format!("Switched to {name} and resumed thread {thread}."),
        };
        self.mount(Entry::App(text));
        if !saved {
            self.notify(
                "Could not save recent agent to config; next bare launch will not return to it.",
                Severity::Warning,
                6,
            );
        }
        // Python's `_mount_previous_thread_hint` (no thread links).
        if had_output && resumable {
            self.mount(Entry::App("Resume previous thread with /threads -r".into()));
        } else if had_output {
            self.mount(Entry::App(format!(
                "Relaunch with {} -r {previous_thread} to resume the previous thread.",
                self.config.prog
            )));
        }
        self.drain_queue()
    }

    /// `/threads -r` resolved its target: the same agent resumes in place;
    /// another agent asks first (Python's
    /// `_confirm_then_resume_cross_agent_thread`).
    pub(super) fn on_resume_target(
        &mut self,
        target: Result<(String, String), String>,
    ) -> Vec<Effect> {
        let (thread, agent) = match target {
            Ok(target) => target,
            Err(message) => {
                self.mount(Entry::App(message));
                return Vec::new();
            }
        };
        if agent == self.config.assistant_id {
            return self.resume_thread(thread);
        }
        if self.agent_switching {
            self.mount(Entry::App("Thread switch already in progress.".into()));
            return Vec::new();
        }
        if self.agent_running || self.shell_running {
            self.mount(Entry::App(
                "Cannot switch agents while a task is running. Interrupt or wait for it to \
                 finish first."
                    .into(),
            ));
            return Vec::new();
        }
        if !self.agent_available(&agent) {
            self.mount(Entry::App(format!(
                "Agent {} is no longer available, so thread {thread} was not resumed.",
                crate::reload::py_str_repr(&agent)
            )));
            return Vec::new();
        }
        vec![Effect::CheckResumeBlock { thread, agent }]
    }

    /// Python's `_thread_resume_block` answered: the block, or the prompt.
    pub(super) fn on_resume_block(
        &mut self,
        thread: String,
        agent: String,
        block: Option<String>,
    ) -> Vec<Effect> {
        if let Some(block) = block {
            self.mount(Entry::App(block));
            return Vec::new();
        }
        self.modal = Some(Modal::ThreadAgentSwitch { thread, agent });
        Vec::new()
    }

    /// Python's `_offer_thread_cwd_switch` (in-session, abort mode
    /// `thread_switch`): the thread's cwd compared with the current one.
    pub(super) fn on_thread_cwd(
        &mut self,
        thread: String,
        agent: String,
        raw: Option<String>,
        status: Option<crate::resume_policy::CwdMatch>,
        settings_change: bool,
    ) -> Vec<Effect> {
        use crate::resume_policy::CwdMatch;
        match (status, raw) {
            (Some(CwdMatch::Unavailable), Some(raw)) => {
                self.notify(
                    format!(
                        "Thread {thread} was last used in {}, but that directory is not \
                         available. Staying in the current directory; local context may be \
                         stale.",
                        crate::reload::py_str_repr(&raw)
                    ),
                    Severity::Warning,
                    10,
                );
                self.start_agent_swap(&agent, Some(thread))
            }
            (Some(CwdMatch::Mismatch(target)), _) => {
                self.modal = Some(Modal::CwdSwitch { thread, agent, target, settings_change });
                Vec::new()
            }
            _ => self.start_agent_swap(&agent, Some(thread)),
        }
    }

    /// Python's `CwdSwitchPromptScreen` keys.
    pub(super) fn cwd_switch_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(Modal::CwdSwitch { thread, agent, target, .. }) = &self.modal else {
            return Vec::new();
        };
        let (thread, agent, target) = (thread.clone(), agent.clone(), target.clone());
        match key.code {
            KeyCode::Enter => {
                self.modal = None;
                vec![Effect::SwitchCwd { target, resume: Some((thread, agent)) }]
            }
            KeyCode::Esc => {
                self.modal = None;
                self.notify(
                    "Continuing in the current directory. Cached local context may be stale and \
                     tools may operate in the wrong project.",
                    Severity::Warning,
                    10,
                );
                self.start_agent_swap(&agent, Some(thread))
            }
            KeyCode::Char('a' | 'A') => {
                self.modal = None;
                self.mount(Entry::App(
                    "Agent switch canceled; staying on the current thread.".into(),
                ));
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// Python's `_switch_process_cwd` finished.
    pub(super) fn on_cwd_switched(
        &mut self,
        target: std::path::PathBuf,
        result: Result<(), String>,
        resume: Option<(String, String)>,
    ) -> Vec<Effect> {
        match (result, resume) {
            (Ok(()), Some((thread, agent))) => {
                let previous = std::mem::replace(&mut self.config.cwd, target);
                self.swap_previous_cwd = Some(previous);
                self.start_agent_swap(&agent, Some(thread))
            }
            (Ok(()), None) => {
                self.config.cwd = target;
                Vec::new()
            }
            (Err(_), Some((thread, agent))) => {
                self.mount(Entry::Error(format!(
                    "Could not switch to agent {} and resume thread {thread}.",
                    crate::reload::py_str_repr(&agent)
                )));
                Vec::new()
            }
            (Err(_), None) => Vec::new(),
        }
    }

    /// Python's `ThreadAgentSwitchPromptScreen` keys.
    pub(super) fn thread_agent_switch_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(Modal::ThreadAgentSwitch { thread, agent }) = &self.modal else {
            return Vec::new();
        };
        let (thread, agent) = (thread.clone(), agent.clone());
        match key.code {
            KeyCode::Enter => {
                self.modal = None;
                vec![Effect::CheckThreadCwd { thread, agent }]
            }
            KeyCode::Esc => {
                self.modal = None;
                self.mount(Entry::App(
                    "Agent switch canceled; staying on the current thread.".into(),
                ));
                Vec::new()
            }
            _ => Vec::new(),
        }
    }
}

impl super::AppConfig {
    /// The profile directory as Python's `PATHS.display` shows it: `~` for
    /// the home directory.
    pub fn agents_root_display(&self) -> String {
        let Some(root) = &self.agents_root else { return "~/.deepagents".to_owned() };
        match self.home.as_ref().and_then(|home| root.strip_prefix(home).ok()) {
            Some(rest) => format!("~/{}", rest.to_string_lossy().replace('\\', "/")),
            None => root.display().to_string(),
        }
    }
}
