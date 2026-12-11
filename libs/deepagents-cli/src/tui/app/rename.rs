//! `/rename` and automatic thread naming: Python's `_rename_current_thread`,
//! `_maybe_auto_name_thread`, `_start_thread_name_generation`,
//! `_generate_thread_name`, `_offer_thread_name`, `_save_thread_name` and
//! `ThreadNameScreen`.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{App, Effect, Modal, Severity};
use crate::thread_names::{MAX_THREAD_NAME_LENGTH, validate_thread_name};
use crate::tui::input::Editor;

/// What a naming attempt produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NameOutcome {
    /// A proposal to confirm (manual) or a name saved (automatic).
    Name(String),
    /// Nothing to show: disabled, already named, or no first response.
    Nothing,
    /// Python's "Send a message before generating a thread name." notice.
    NeedMessage,
    /// Python's "Could not generate a thread name: {reason}".
    Failed(String),
}

/// Python's `ThreadNameScreen`: an editable proposal.
#[derive(Debug, Clone)]
pub struct ThreadNameEditor {
    /// The thread named.
    pub thread_id: String,
    /// The name field.
    pub input: Editor,
    /// The validation error shown below the field.
    pub error: String,
}

impl App {
    /// `/rename [NAME]`.
    pub(super) fn rename_command(&mut self, args: &str) -> Vec<Effect> {
        let thread_id = self.thread_id.clone();
        if !args.trim().is_empty() {
            return match validate_thread_name(args) {
                Ok(name) => self.save_thread_name(thread_id, name),
                Err(error) => {
                    self.notify(error, Severity::Error, 5);
                    Vec::new()
                }
            };
        }
        self.start_thread_name_generation(thread_id, false)
    }

    /// Python's `_load_thread_name`: clears the name on a thread switch,
    /// then reads it.
    pub(super) fn load_thread_name(&mut self) -> Effect {
        self.thread_name_revision += 1;
        if self.thread_id != self.thread_name_owner {
            self.thread_name.clear();
            self.thread_name_owner.clone_from(&self.thread_id);
        }
        Effect::LoadThreadName {
            thread_id: self.thread_id.clone(),
            revision: self.thread_name_revision,
        }
    }

    /// Python's `_maybe_auto_name_thread`, after a first completed response.
    pub(super) fn maybe_auto_name_thread(&mut self, thread_id: String) -> Vec<Effect> {
        if self.auto_named_threads.contains(&thread_id) || self.exit.is_some() {
            return Vec::new();
        }
        self.auto_named_threads.insert(thread_id.clone());
        self.start_thread_name_generation(thread_id, true)
    }

    fn start_thread_name_generation(&mut self, thread_id: String, automatic: bool) -> Vec<Effect> {
        if self.thread_name_tasks.contains(&thread_id) {
            if !automatic {
                self.notify("A thread name is already being generated.", Severity::Information, 5);
            }
            return Vec::new();
        }
        self.thread_name_revision += 1;
        self.thread_name_tasks.insert(thread_id.clone());
        if !automatic {
            self.notify("Generating a thread name...", Severity::Information, 5);
        }
        vec![Effect::GenerateThreadName {
            thread_id,
            automatic,
            revision: self.thread_name_revision,
        }]
    }

    pub(super) fn thread_name_generated(
        &mut self,
        thread_id: String,
        automatic: bool,
        revision: u64,
        outcome: NameOutcome,
    ) -> Vec<Effect> {
        self.thread_name_tasks.remove(&thread_id);
        let current = thread_id == self.thread_id && self.exit.is_none();
        match outcome {
            NameOutcome::Name(name) if automatic => {
                self.set_cached_thread_name(&thread_id, &name);
                if current {
                    return vec![self.load_thread_name()];
                }
            }
            NameOutcome::Name(name) => {
                if revision == self.thread_name_revision && current {
                    let mut input = Editor::default();
                    input.set_text(&name);
                    self.modal = Some(Modal::ThreadName(ThreadNameEditor {
                        thread_id,
                        input,
                        error: String::new(),
                    }));
                }
            }
            NameOutcome::NeedMessage if !automatic && current => {
                self.notify(
                    "Send a message before generating a thread name.",
                    Severity::Information,
                    5,
                );
            }
            NameOutcome::Failed(reason) if !automatic && current => {
                self.notify(
                    format!("Could not generate a thread name: {reason}"),
                    Severity::Error,
                    5,
                );
            }
            _ => {}
        }
        Vec::new()
    }

    fn save_thread_name(&mut self, thread_id: String, name: String) -> Vec<Effect> {
        if thread_id != self.thread_id || self.exit.is_some() {
            return Vec::new();
        }
        // Invalidates proposals still in flight.
        self.thread_name_revision += 1;
        vec![Effect::SaveThreadName { thread_id, name }]
    }

    pub(super) fn thread_name_saved(
        &mut self,
        thread_id: String,
        name: String,
        result: Result<bool, String>,
    ) -> Vec<Effect> {
        match result {
            Ok(false) => {
                self.notify("Send a message before naming this thread.", Severity::Information, 5);
            }
            Ok(true) => {
                self.set_cached_thread_name(&thread_id, &name);
                if thread_id == self.thread_id {
                    self.thread_name_revision += 1;
                    self.thread_name.clone_from(&name);
                    self.thread_name_owner.clone_from(&thread_id);
                    self.notify(format!("Thread renamed: {name}"), Severity::Information, 5);
                }
            }
            Err(error) => {
                self.notify(format!("Could not rename thread: {error}"), Severity::Error, 5);
            }
        }
        Vec::new()
    }

    fn set_cached_thread_name(&mut self, thread_id: &str, name: &str) {
        for thread in &mut self.threads_cache {
            if thread.thread_id == thread_id {
                thread.thread_name = Some(name.to_owned());
            }
        }
    }

    /// Keys of the `ThreadNameScreen`.
    pub(super) fn thread_name_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(Modal::ThreadName(editor)) = &mut self.modal else { return Vec::new() };
        match key.code {
            KeyCode::Esc => {
                self.modal = None;
                Vec::new()
            }
            KeyCode::Enter => match validate_thread_name(&editor.input.text()) {
                Ok(name) => {
                    let thread_id = editor.thread_id.clone();
                    self.modal = None;
                    self.save_thread_name(thread_id, name)
                }
                Err(error) => {
                    editor.error = error;
                    Vec::new()
                }
            },
            KeyCode::Backspace => {
                editor.input.backspace();
                Vec::new()
            }
            KeyCode::Delete => {
                editor.input.delete();
                Vec::new()
            }
            KeyCode::Left => {
                editor.input.left();
                Vec::new()
            }
            KeyCode::Right => {
                editor.input.right();
                Vec::new()
            }
            KeyCode::Home => {
                editor.input.home();
                Vec::new()
            }
            KeyCode::End => {
                editor.input.end();
                Vec::new()
            }
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                // Textual's `Input(max_length=50)`.
                if editor.input.text().chars().count() < MAX_THREAD_NAME_LENGTH {
                    editor.input.insert(&c.to_string());
                }
                Vec::new()
            }
            _ => Vec::new(),
        }
    }
}
