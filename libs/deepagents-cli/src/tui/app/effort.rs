//! `/effort`: Python's `_handle_effort_command`, `_show_effort_selector`
//! and `EffortSelectorScreen`. The runtime applies the effort
//! (`_set_effort_override`) by rebuilding the agent with the session params.

use crossterm::event::{KeyCode, KeyEvent};

use super::{App, Effect, Entry, Modal, Severity};

/// Python's `EffortSelectorScreen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffortSelector {
    /// The model the efforts belong to.
    pub spec: String,
    /// Supported efforts.
    pub efforts: Vec<String>,
    /// The session effort, if any.
    pub current: Option<String>,
    /// The profile default, if known.
    pub default: Option<String>,
    /// The highlighted row.
    pub selected: usize,
}

impl EffortSelector {
    /// A selector highlighting the current, else the default effort.
    pub fn new(
        spec: String,
        efforts: Vec<String>,
        current: Option<String>,
        default: Option<String>,
    ) -> Self {
        let highlighted = current.as_ref().or(default.as_ref());
        let selected = highlighted.and_then(|h| efforts.iter().position(|e| e == h)).unwrap_or(0);
        Self { spec, efforts, current, default, selected }
    }

    /// Python's `_format_label`: the effort and its `(current, default)`
    /// markers.
    pub fn label(&self, effort: &str) -> (String, String) {
        let mut markers = Vec::new();
        if self.current.as_deref() == Some(effort) {
            markers.push("current");
        }
        if self.default.as_deref() == Some(effort) {
            markers.push("default");
        }
        let suffix =
            if markers.is_empty() { String::new() } else { format!(" ({})", markers.join(", ")) };
        (effort.to_owned(), suffix)
    }

    /// The subtitle: the spec, or Python's unknown-default notice.
    pub fn subtitle(&self) -> String {
        if self.current.is_none() && self.default.is_none() {
            "Provider default unknown — select an explicit effort".into()
        } else {
            self.spec.clone()
        }
    }
}

impl App {
    /// `/effort [LEVEL|clear]`.
    pub(super) fn effort_command(&mut self, command: &str) -> Vec<Effect> {
        let raw = command.trim().get("/effort".len()..).unwrap_or_default().trim().to_owned();
        if raw.is_empty() {
            return vec![Effect::OpenEffortSelector { command: command.trim().to_owned() }];
        }
        self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
        vec![Effect::SetEffort { effort: raw, spec: None }]
    }

    /// The selector's context resolved: open it, or show why it cannot.
    pub(super) fn effort_selector_ready(
        &mut self,
        command: String,
        result: Result<EffortSelector, String>,
    ) -> Vec<Effect> {
        match result {
            Ok(selector) => self.modal = Some(Modal::Effort(selector)),
            Err(message) => {
                self.mount(Entry::User { text: command, cancelled: false });
                self.mount(Entry::App(message));
            }
        }
        Vec::new()
    }

    /// Effort results: `true` marks Python's `ErrorMessage`.
    pub(super) fn effort_messages(&mut self, messages: Vec<(bool, String)>) -> Vec<Effect> {
        for (error, text) in messages {
            self.mount(if error { Entry::Error(text) } else { Entry::App(text) });
        }
        Vec::new()
    }

    /// Python's deferred `effort_change`, run once the task completes.
    pub(super) fn apply_deferred_effort(&mut self) -> Vec<Effect> {
        match self.deferred_effort.take() {
            Some((spec, effort)) => vec![Effect::SetEffort { effort, spec: Some(spec) }],
            None => Vec::new(),
        }
    }

    /// Keys of the `EffortSelectorScreen`.
    pub(super) fn effort_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(Modal::Effort(selector)) = &mut self.modal else { return Vec::new() };
        let count = selector.efforts.len().max(1);
        match key.code {
            KeyCode::Esc => {
                self.modal = None;
                Vec::new()
            }
            KeyCode::Down | KeyCode::Tab => {
                selector.selected = (selector.selected + 1) % count;
                Vec::new()
            }
            KeyCode::Up | KeyCode::BackTab => {
                selector.selected = (selector.selected + count - 1) % count;
                Vec::new()
            }
            KeyCode::Enter => {
                let Some(effort) = selector.efforts.get(selector.selected).cloned() else {
                    return Vec::new();
                };
                let spec = selector.spec.clone();
                self.modal = None;
                if self.busy() {
                    self.deferred_effort = Some((spec, effort.clone()));
                    self.notify(
                        format!(
                            "Reasoning effort change to {effort} is pending until the current \
                             task completes."
                        ),
                        Severity::Information,
                        5,
                    );
                    return Vec::new();
                }
                vec![Effect::SetEffort { effort, spec: Some(spec) }]
            }
            _ => Vec::new(),
        }
    }
}
