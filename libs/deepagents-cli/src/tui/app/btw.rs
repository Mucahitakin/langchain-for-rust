//! `/btw`: Python's `/btw` dispatch and `BtwScreen`, a side conversation
//! with follow-ups and app-owned history per thread.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{App, Effect, Modal, Severity};
use crate::tui::input::Editor;

/// Python's `_MAX_QUESTION_LENGTH`.
const MAX_QUESTION_LENGTH: usize = 16_000;

/// One exchange shown in the side conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BtwExchange {
    /// The question.
    pub question: String,
    /// The answer so far.
    pub answer: String,
    /// Python's `format_agent_exception` text when it failed.
    pub error: Option<String>,
}

/// Python's `BtwScreen`.
#[derive(Debug, Clone)]
pub struct BtwScreen {
    /// The thread asked about.
    pub thread_id: String,
    /// The side-question editor.
    pub input: Editor,
    /// Restored and new exchanges.
    pub exchanges: Vec<BtwExchange>,
    /// An answer is being generated.
    pub pending: bool,
    /// Identifies the generation, so a cancelled one is ignored.
    pub generation: u64,
}

impl BtwScreen {
    /// Python's `_help_text`.
    pub fn help(&self, bullet: &str, newline: &str) -> String {
        let mut hints = vec!["Enter submit".to_owned(), format!("{newline} newline")];
        if !self.exchanges.is_empty() {
            hints.push("Tab history/input".into());
            hints.push("Ctrl+X clear".into());
        }
        hints.push("Esc hide".into());
        hints.join(&format!(" {bullet} "))
    }

    /// The editor placeholder.
    pub fn placeholder(&self) -> &'static str {
        if self.exchanges.is_empty() {
            "Ask anything about this conversation"
        } else {
            "Ask a follow-up"
        }
    }
}

impl App {
    /// `/btw [question]`.
    pub(super) fn btw_command(&mut self, command: &str) -> Vec<Effect> {
        let question = command.trim().split_once(char::is_whitespace).map_or("", |(_, q)| q.trim());
        vec![Effect::CheckBtw { thread_id: self.thread_id.clone(), question: question.to_owned() }]
    }

    /// Python's `_has_conversation_messages` answered: open the screen.
    pub(super) fn btw_checked(
        &mut self,
        thread_id: String,
        question: String,
        has_messages: bool,
    ) -> Vec<Effect> {
        if thread_id != self.thread_id {
            return Vec::new();
        }
        // A turn whose prompt is in flight counts as a conversation.
        if !has_messages && !(self.agent_running && self.active_user.is_some()) {
            self.notify("Send a message before asking /btw.", Severity::Information, 5);
            return Vec::new();
        }
        let exchanges = self
            .btw_history
            .get(&thread_id)
            .map(|history| {
                history
                    .iter()
                    .map(|(question, answer)| BtwExchange {
                        question: question.clone(),
                        answer: answer.clone(),
                        error: None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        self.modal = Some(Modal::Btw(BtwScreen {
            thread_id,
            input: Editor::default(),
            exchanges,
            pending: false,
            generation: 0,
        }));
        if question.is_empty() { Vec::new() } else { self.start_btw(question) }
    }

    fn start_btw(&mut self, question: String) -> Vec<Effect> {
        self.btw_generation += 1;
        let generation = self.btw_generation;
        let history = self.btw_history.get(&self.thread_id).cloned().unwrap_or_default();
        let Some(Modal::Btw(screen)) = &mut self.modal else { return Vec::new() };
        screen.pending = true;
        screen.generation = generation;
        screen.input.clear();
        screen.exchanges.push(BtwExchange {
            question: question.clone(),
            answer: String::new(),
            error: None,
        });
        vec![Effect::AskBtw { thread_id: screen.thread_id.clone(), question, history, generation }]
    }

    /// A streamed answer fragment.
    pub(super) fn btw_text(&mut self, generation: u64, fragment: &str) -> Vec<Effect> {
        if let Some(Modal::Btw(screen)) = &mut self.modal
            && screen.generation == generation
            && screen.pending
            && let Some(exchange) = screen.exchanges.last_mut()
        {
            exchange.answer.push_str(fragment);
        }
        Vec::new()
    }

    /// The answer finished: record it in the thread's side history.
    pub(super) fn btw_answered(
        &mut self,
        thread_id: String,
        question: String,
        generation: u64,
        result: Result<String, String>,
    ) -> Vec<Effect> {
        if let Ok(text) = &result {
            self.btw_history.entry(thread_id).or_default().push((question, text.clone()));
        }
        if let Some(Modal::Btw(screen)) = &mut self.modal
            && screen.generation == generation
            && screen.pending
        {
            screen.pending = false;
            if let Some(exchange) = screen.exchanges.last_mut() {
                match result {
                    Ok(text) => exchange.answer = text,
                    Err(error) => exchange.error = Some(error),
                }
            }
        }
        Vec::new()
    }

    /// Keys of the `BtwScreen`.
    pub(super) fn btw_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let newline_shortcut = self.config.newline_shortcut.to_lowercase();
        let Some(Modal::Btw(screen)) = &mut self.modal else { return Vec::new() };
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => {
                // Python's `action_cancel`: the worker is cancelled.
                self.btw_generation += 1;
                self.modal = None;
                Vec::new()
            }
            KeyCode::Char('x') if ctrl => {
                // Python's `action_clear`.
                self.btw_generation += 1;
                let thread_id = screen.thread_id.clone();
                screen.exchanges.clear();
                screen.pending = false;
                screen.input.clear();
                self.btw_history.remove(&thread_id);
                Vec::new()
            }
            KeyCode::Char('j') if ctrl => {
                if !screen.pending {
                    screen.input.insert("\n");
                }
                Vec::new()
            }
            KeyCode::Enter
                if key.modifiers.intersects(KeyModifiers::SHIFT | KeyModifiers::ALT)
                    && !newline_shortcut.is_empty() =>
            {
                if !screen.pending {
                    screen.input.insert("\n");
                }
                Vec::new()
            }
            KeyCode::Enter => {
                if screen.pending {
                    return Vec::new();
                }
                let question = screen.input.text().trim().to_owned();
                if question.is_empty() {
                    return Vec::new();
                }
                if question.chars().count() > MAX_QUESTION_LENGTH {
                    self.notify(
                        "Question must contain at most 16,000 characters.",
                        Severity::Warning,
                        5,
                    );
                    return Vec::new();
                }
                self.start_btw(question)
            }
            _ if screen.pending => Vec::new(),
            KeyCode::Backspace => {
                screen.input.backspace();
                Vec::new()
            }
            KeyCode::Delete => {
                screen.input.delete();
                Vec::new()
            }
            KeyCode::Left => {
                screen.input.left();
                Vec::new()
            }
            KeyCode::Right => {
                screen.input.right();
                Vec::new()
            }
            KeyCode::Char(c) if !ctrl => {
                screen.input.insert(&c.to_string());
                Vec::new()
            }
            _ => Vec::new(),
        }
    }
}
