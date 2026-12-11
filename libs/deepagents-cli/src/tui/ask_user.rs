//! The `ask_user` prompt, Python's `AskUserMenu` (`tui/widgets/ask_user.py`):
//! one or more questions, answered with free text, one choice, or several.

use std::sync::LazyLock;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use serde_json::Value;

use crate::ask_user::{ask_user_answer_is_empty, encode_multi_select_answer};
use crate::tui::glyphs::TuiGlyphs;
use crate::tui::input::Editor;

/// Python's `OTHER_CHOICE_LABEL`.
pub const OTHER_CHOICE_LABEL: &str = "Other (type your answer)";
/// Python's `ADD_ANOTHER_OTHER_LABEL`.
pub const ADD_ANOTHER_OTHER_LABEL: &str = "Add another custom answer";
/// Python's `MAX_MULTI_SELECT_OTHER_ENTRIES`.
pub const MAX_MULTI_SELECT_OTHER_ENTRIES: usize = 10;
/// Python's `MISSING_ANSWER_TOAST`.
pub const MISSING_ANSWER_TOAST: &str =
    "Please provide an answer to all questions before continuing.";
/// Python's `MISSING_OTHER_TEXT_TOAST`.
pub const MISSING_OTHER_TEXT_TOAST: &str = "Please type a custom answer for Other, or uncheck it.";
/// Python's `MAX_OTHER_ENTRIES_TOAST`.
pub const MAX_OTHER_ENTRIES_TOAST: &str = "At most 10 custom answers can be added to one question. \
                                           Combine values into an existing field to add more.";

static TRAILING_ANNOTATION: LazyLock<Option<regex::Regex>> = LazyLock::new(|| {
    regex::Regex::new(
        r"(?i)\s*(?:[-\x{2013}\x{2014}]\s*(?:optional|required)|\((?:optional|required)[.!?]?\)|\[(?:optional|required)[.!?]?\])[.!?]*\s*$",
    )
    .ok()
});

/// Python's `_TRAILING_ANNOTATION_RE.sub("", text)`.
pub fn strip_trailing_annotation(text: &str) -> String {
    match TRAILING_ANNOTATION.as_ref() {
        Some(pattern) => pattern.replace(text, "").into_owned(),
        None => text.to_owned(),
    }
}

/// Python's `QuestionType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuestionType {
    /// `text`.
    Text,
    /// `multiple_choice`.
    MultipleChoice,
    /// `multi_select`.
    MultiSelect,
}

impl QuestionType {
    fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::MultipleChoice => "multiple_choice",
            Self::MultiSelect => "multi_select",
        }
    }
}

/// A custom answer slot of a `multi_select` question.
#[derive(Debug, Clone, Default)]
pub struct OtherEntry {
    /// Ticked.
    pub checked: bool,
    /// Its text.
    pub input: Editor,
}

/// Python's `_QuestionWidget`.
#[derive(Debug, Clone)]
pub struct QuestionState {
    /// The question, trailing annotations removed.
    pub text: String,
    /// Its type, `text` when choices are missing.
    pub kind: QuestionType,
    /// Choice values.
    pub choices: Vec<String>,
    /// Python's `required` (default `true`).
    pub required: bool,
    /// The row the cursor is on.
    pub cursor: usize,
    /// The text input of a `text` question.
    pub text_input: Editor,
    /// The `Other` input of a `multiple_choice` question.
    pub other_input: Editor,
    /// `Other` is the choice of a `multiple_choice` question.
    pub other_selected: bool,
    /// Ticked choices of a `multi_select` question.
    pub checked: Vec<bool>,
    /// Custom slots of a `multi_select` question.
    pub others: Vec<OtherEntry>,
    /// Focus is in a text input rather than on the choices.
    pub in_input: bool,
    max_other_notified: bool,
}

impl QuestionState {
    fn new(question: &Value, index: usize) -> Self {
        let raw_type = question.get("type").and_then(Value::as_str).unwrap_or("text");
        let mut kind = match raw_type {
            "text" => QuestionType::Text,
            "multiple_choice" => QuestionType::MultipleChoice,
            "multi_select" => QuestionType::MultiSelect,
            other => {
                tracing::warn!(
                    "ask_user question {index} has unrecognized type {other:?}; rendering as text"
                );
                QuestionType::Text
            }
        };
        let choices: Vec<String> = question
            .get("choices")
            .and_then(Value::as_array)
            .map(|choices| {
                choices
                    .iter()
                    .map(|c| c.get("value").and_then(Value::as_str).unwrap_or_default().to_owned())
                    .collect()
            })
            .unwrap_or_default();
        if kind != QuestionType::Text && choices.is_empty() {
            tracing::warn!(
                "ask_user {} question {index} has no choices; rendering as text",
                kind.as_str()
            );
            kind = QuestionType::Text;
        }
        let checked = vec![false; choices.len()];
        Self {
            text: strip_trailing_annotation(
                question.get("question").and_then(Value::as_str).unwrap_or_default(),
            ),
            kind,
            choices,
            required: question.get("required").and_then(Value::as_bool).unwrap_or(true),
            cursor: 0,
            text_input: Editor::default(),
            other_input: Editor::default(),
            other_selected: false,
            checked,
            others: if kind == QuestionType::MultiSelect {
                vec![OtherEntry::default()]
            } else {
                Vec::new()
            },
            in_input: kind == QuestionType::Text,
            max_other_notified: false,
        }
    }

    /// Rows of the choices: choices, then `Other` (or the custom slots).
    pub fn rows(&self) -> usize {
        match self.kind {
            QuestionType::Text => 0,
            QuestionType::MultipleChoice => self.choices.len() + 1,
            QuestionType::MultiSelect => self.choices.len() + self.others.len(),
        }
    }

    /// The label of a custom slot, Python's `_other_label`.
    pub fn other_label(index: usize) -> &'static str {
        if index == 0 { OTHER_CHOICE_LABEL } else { ADD_ANOTHER_OTHER_LABEL }
    }

    fn other_at(&self, cursor: usize) -> Option<usize> {
        let index = cursor.checked_sub(self.choices.len())?;
        (index < self.others.len()).then_some(index)
    }

    fn entry_filled(entry: &OtherEntry) -> bool {
        entry.checked && !entry.input.text().trim().is_empty()
    }

    /// The input that has focus.
    pub fn focused_input(&mut self) -> Option<&mut Editor> {
        if !self.in_input {
            return None;
        }
        match self.kind {
            QuestionType::Text => Some(&mut self.text_input),
            QuestionType::MultipleChoice => Some(&mut self.other_input),
            QuestionType::MultiSelect => {
                let index = self.other_at(self.cursor)?;
                Some(&mut self.others[index].input)
            }
        }
    }

    /// Focus is in a ticked custom slot (Esc unticks it).
    pub fn can_uncheck_other(&self) -> bool {
        self.kind == QuestionType::MultiSelect
            && self.in_input
            && self.other_at(self.cursor).is_some_and(|i| self.others[i].checked)
    }

    /// Python's `get_answer`.
    pub fn answer(&self) -> String {
        match self.kind {
            QuestionType::Text => self.text_input.text(),
            QuestionType::MultiSelect => {
                let mut selected: Vec<String> = self
                    .choices
                    .iter()
                    .zip(&self.checked)
                    .filter(|(_, checked)| **checked)
                    .map(|(value, _)| value.clone())
                    .collect();
                for entry in self.others.iter().filter(|e| e.checked) {
                    let text = entry.input.text().trim().to_owned();
                    if !text.is_empty() && !selected.contains(&text) {
                        selected.push(text);
                    }
                }
                encode_multi_select_answer(&selected)
            }
            QuestionType::MultipleChoice => {
                if self.other_selected {
                    self.other_input.text()
                } else {
                    self.choices.get(self.cursor).cloned().unwrap_or_default()
                }
            }
        }
    }

    /// Python's `answer_is_empty`.
    pub fn answer_is_empty(&self) -> bool {
        ask_user_answer_is_empty(&self.answer(), Some(self.kind.as_str()))
    }

    /// Python's `validate_for_submit`.
    pub fn validate(&self) -> Option<&'static str> {
        if self.kind != QuestionType::MultiSelect {
            return None;
        }
        if self.others.iter().any(|e| e.checked && e.input.text().trim().is_empty()) {
            return Some(MISSING_OTHER_TEXT_TOAST);
        }
        (self.required && self.answer_is_empty()).then_some(MISSING_ANSWER_TOAST)
    }

    /// Python's `sync_other_slots`: one empty slot after the filled ones.
    /// Returns a toast when the cap is reached the first time.
    fn sync_other_slots(&mut self) -> Option<&'static str> {
        if self.kind != QuestionType::MultiSelect || self.others.is_empty() {
            return None;
        }
        while self.others.len() > 1 {
            let n = self.others.len();
            let last = &self.others[n - 1];
            if last.checked || !last.input.text().trim().is_empty() {
                break;
            }
            if Self::entry_filled(&self.others[n - 2]) {
                break;
            }
            self.others.pop();
            if self.cursor >= self.rows() {
                self.cursor = self.rows().saturating_sub(1);
                self.update_selection(false);
            }
        }
        if !self.others.last().is_some_and(Self::entry_filled) {
            return None;
        }
        if self.others.len() < MAX_MULTI_SELECT_OTHER_ENTRIES {
            self.others.push(OtherEntry::default());
            return None;
        }
        if self.max_other_notified {
            return None;
        }
        self.max_other_notified = true;
        Some(MAX_OTHER_ENTRIES_TOAST)
    }

    /// Python's `_update_choice_selection`.
    fn update_selection(&mut self, focus_other: bool) {
        match self.kind {
            QuestionType::MultipleChoice => {
                self.other_selected = self.cursor == self.choices.len();
                self.in_input = self.other_selected && focus_other;
            }
            QuestionType::MultiSelect => {
                if focus_other && self.other_at(self.cursor).is_some_and(|i| self.others[i].checked)
                {
                    self.in_input = true;
                }
            }
            QuestionType::Text => {}
        }
    }

    /// Python's `focus_input`.
    fn focus(&mut self) {
        self.in_input = match self.kind {
            QuestionType::Text => true,
            QuestionType::MultipleChoice => self.other_selected,
            QuestionType::MultiSelect => {
                self.other_at(self.cursor).is_some_and(|i| self.others[i].checked)
            }
        };
    }

    /// Python's `action_move_up`.
    fn move_up(&mut self) {
        if self.kind == QuestionType::Text {
            return;
        }
        if self.in_input {
            if self.kind == QuestionType::MultipleChoice {
                self.cursor = self.choices.len().saturating_sub(1);
                self.update_selection(true);
            }
            self.in_input = false;
            return;
        }
        if self.cursor > 0 {
            self.cursor -= 1;
            self.update_selection(true);
        }
    }

    /// Python's `action_move_down`.
    fn move_down(&mut self) {
        if self.kind == QuestionType::Text {
            return;
        }
        if self.in_input {
            if self.kind == QuestionType::MultiSelect && self.cursor + 1 < self.rows() {
                self.cursor += 1;
                self.in_input = false;
            }
            return;
        }
        if self.cursor + 1 < self.rows() {
            self.cursor += 1;
            self.update_selection(true);
        }
    }

    /// Python's `action_toggle_choice`.
    fn toggle(&mut self) -> Option<&'static str> {
        if self.kind != QuestionType::MultiSelect {
            return None;
        }
        if let Some(index) = self.other_at(self.cursor) {
            let checked = !self.others[index].checked;
            self.others[index].checked = checked;
            self.in_input = checked;
            return self.sync_other_slots();
        }
        if let Some(checked) = self.checked.get_mut(self.cursor) {
            *checked = !*checked;
        }
        None
    }
}

/// What a key did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AskUserOutcome {
    /// Nothing to report.
    None,
    /// A warning toast.
    Toast(&'static str),
    /// All questions answered.
    Answered(Vec<String>),
    /// Esc.
    Cancelled,
}

/// Python's `AskUserMenu`.
#[derive(Debug, Clone)]
pub struct AskUserMenu {
    /// The interrupt it answers.
    pub interrupt_id: String,
    /// The questions.
    pub questions: Vec<QuestionState>,
    /// The active question.
    pub current: usize,
    confirmed: Vec<bool>,
}

impl AskUserMenu {
    /// From the interrupt value's `questions`.
    pub fn new(interrupt_id: String, questions: &[Value]) -> Self {
        let questions: Vec<QuestionState> =
            questions.iter().enumerate().map(|(i, q)| QuestionState::new(q, i)).collect();
        let confirmed = vec![false; questions.len()];
        Self { interrupt_id, questions, current: 0, confirmed }
    }

    /// The title, Python's `compose`.
    pub fn title(&self, glyphs: &TuiGlyphs) -> String {
        let count = self.questions.len();
        if count == 1 {
            format!("{} Agent has a question for you", glyphs.cursor)
        } else {
            format!("{} Agent has {count} Questions for you", glyphs.cursor)
        }
    }

    /// The question line, Python's markdown with its markers.
    pub fn question_markdown(&self, index: usize) -> String {
        let Some(q) = self.questions.get(index) else { return String::new() };
        let prefix =
            if self.questions.len() > 1 { format!("**{}.** ", index + 1) } else { String::new() };
        let mut markers = Vec::new();
        if q.required {
            markers.push("required");
        }
        if q.kind == QuestionType::MultiSelect {
            markers.push("select all that apply");
        }
        let suffix =
            if markers.is_empty() { String::new() } else { format!(" *({})*", markers.join(", ")) };
        format!("{prefix}{}{suffix}", q.text)
    }

    /// The focused text input of the active question (Python's
    /// `_focused_ask_user_editor`), for Ctrl+G.
    pub fn focused_input(&mut self) -> Option<&mut Editor> {
        self.questions.get_mut(self.current)?.focused_input()
    }

    /// Python's `_show_editor_hint`: a text input has focus.
    pub fn editor_focused(&self) -> bool {
        self.questions.get(self.current).is_some_and(|q| {
            q.in_input && (q.kind != QuestionType::MultiSelect || q.other_at(q.cursor).is_some())
        })
    }

    /// Python's `_render_help`; `editor` is `editor_display_name()`.
    pub fn help(&self, glyphs: &TuiGlyphs, newline: &str, editor: Option<&str>) -> String {
        let mut parts = vec![format!("{}/{} move", glyphs.arrow_up, glyphs.arrow_down)];
        if self.questions.iter().any(|q| q.kind == QuestionType::MultiSelect) {
            parts.push("Space toggle".into());
        }
        parts.push("Enter to continue".into());
        parts.push(format!("{newline} newline"));
        if self.editor_focused() {
            parts.push(match editor {
                Some(editor) => format!("Ctrl+G edit in {editor}"),
                None => "Ctrl+G external editor".into(),
            });
        }
        if self.questions.len() > 1 {
            parts.push("Tab/Shift+Tab switch question".into());
        }
        let deselect =
            self.questions.get(self.current).is_some_and(QuestionState::can_uncheck_other);
        parts.push(if deselect { "Esc to deselect" } else { "Esc to cancel" }.into());
        parts.join(&format!(" {} ", glyphs.bullet))
    }

    fn set_active(&mut self, index: usize) {
        self.current = index;
        if let Some(q) = self.questions.get_mut(index) {
            q.focus();
        }
    }

    /// Python's `confirm_and_advance`.
    fn confirm_and_advance(&mut self, index: usize) -> AskUserOutcome {
        if let Some(confirmed) = self.confirmed.get_mut(index) {
            *confirmed = true;
        }
        if let Some(next) = (index + 1..self.questions.len()).find(|&i| !self.confirmed[i]) {
            self.set_active(next);
            return AskUserOutcome::None;
        }
        for i in 0..self.questions.len() {
            let q = &self.questions[i];
            let error = q
                .validate()
                .or_else(|| (q.required && q.answer_is_empty()).then_some(MISSING_ANSWER_TOAST));
            if let Some(error) = error {
                self.confirmed[i] = false;
                self.set_active(i);
                return AskUserOutcome::Toast(error);
            }
        }
        AskUserOutcome::Answered(self.questions.iter().map(QuestionState::answer).collect())
    }

    /// A key.
    pub fn on_key(&mut self, key: KeyEvent) -> AskUserOutcome {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let newline = key
            .modifiers
            .intersects(KeyModifiers::SHIFT | KeyModifiers::ALT | KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => {
                let index = self.current;
                if let Some(q) = self.questions.get_mut(index)
                    && q.can_uncheck_other()
                {
                    let toast = q.toggle();
                    q.in_input = false;
                    return toast.map_or(AskUserOutcome::None, AskUserOutcome::Toast);
                }
                return AskUserOutcome::Cancelled;
            }
            KeyCode::Tab => {
                if self.current + 1 < self.questions.len() {
                    self.set_active(self.current + 1);
                }
                return AskUserOutcome::None;
            }
            KeyCode::BackTab => {
                if self.current > 0 {
                    self.set_active(self.current - 1);
                }
                return AskUserOutcome::None;
            }
            _ => {}
        }
        let index = self.current;
        let Some(q) = self.questions.get_mut(index) else { return AskUserOutcome::None };
        if q.in_input {
            let choice = q.kind != QuestionType::Text;
            let Some(editor) = q.focused_input() else { return AskUserOutcome::None };
            match key.code {
                KeyCode::Enter if newline => editor.insert("\n"),
                KeyCode::Char('j') if ctrl => editor.insert("\n"),
                KeyCode::Enter => {
                    // Python's `on_ask_user_text_area_submitted`.
                    if let Some(error) = q.validate() {
                        return AskUserOutcome::Toast(error);
                    }
                    if !q.answer_is_empty() || !q.required {
                        return self.confirm_and_advance(index);
                    }
                    return AskUserOutcome::Toast(MISSING_ANSWER_TOAST);
                }
                KeyCode::Up if choice && editor.on_first_row() => q.move_up(),
                KeyCode::Down if choice && editor.on_last_row() => q.move_down(),
                KeyCode::Up => editor.up(),
                KeyCode::Down => editor.down(),
                KeyCode::Char(c) if !ctrl => editor.insert(&c.to_string()),
                KeyCode::Backspace => editor.backspace(),
                KeyCode::Delete => editor.delete(),
                KeyCode::Left => editor.left(),
                KeyCode::Right => editor.right(),
                KeyCode::Home => editor.home(),
                KeyCode::End => editor.end(),
                _ => return AskUserOutcome::None,
            }
            // Python's `on_text_area_changed`.
            return q.sync_other_slots().map_or(AskUserOutcome::None, AskUserOutcome::Toast);
        }
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => q.move_up(),
            KeyCode::Down | KeyCode::Char('j') => q.move_down(),
            KeyCode::Char(' ') => {
                return q.toggle().map_or(AskUserOutcome::None, AskUserOutcome::Toast);
            }
            KeyCode::Enter => return self.select_or_submit(index),
            KeyCode::Char(c) if !ctrl && q.kind == QuestionType::MultiSelect => {
                // Typing on an unticked custom slot ticks it.
                if let Some(slot) = q.other_at(q.cursor)
                    && !q.others[slot].checked
                {
                    let toast = q.toggle();
                    q.others[slot].input.insert(&c.to_string());
                    let more = q.sync_other_slots();
                    return toast.or(more).map_or(AskUserOutcome::None, AskUserOutcome::Toast);
                }
            }
            _ => {}
        }
        AskUserOutcome::None
    }

    /// Python's `action_select_or_submit`.
    fn select_or_submit(&mut self, index: usize) -> AskUserOutcome {
        let Some(q) = self.questions.get_mut(index) else { return AskUserOutcome::None };
        match q.kind {
            QuestionType::MultiSelect => {
                if let Some(toast) = q.sync_other_slots() {
                    return AskUserOutcome::Toast(toast);
                }
                if let Some(error) = q.validate() {
                    return AskUserOutcome::Toast(error);
                }
                self.confirm_and_advance(index)
            }
            QuestionType::MultipleChoice => {
                if q.cursor == q.choices.len() {
                    q.other_selected = true;
                    q.in_input = true;
                    AskUserOutcome::None
                } else {
                    q.other_selected = false;
                    self.confirm_and_advance(index)
                }
            }
            QuestionType::Text => AskUserOutcome::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn strips_annotations() {
        assert_eq!(strip_trailing_annotation("Name? (optional)"), "Name?");
        assert_eq!(strip_trailing_annotation("Pick one - Required."), "Pick one");
        assert_eq!(strip_trailing_annotation("Keep [x]"), "Keep [x]");
    }

    #[test]
    fn answers_each_kind() {
        let questions = vec![
            json!({"question": "Name?", "type": "text"}),
            json!({"question": "Color?", "type": "multiple_choice", "choices": [{"value": "red"}, {"value": "blue"}]}),
            json!({"question": "Tags?", "type": "multi_select", "choices": [{"value": "a"}, {"value": "b"}]}),
        ];
        let mut menu = AskUserMenu::new("i".into(), &questions);
        assert_eq!(menu.on_key(key(KeyCode::Enter)), AskUserOutcome::Toast(MISSING_ANSWER_TOAST));
        for c in "Ada".chars() {
            menu.on_key(key(KeyCode::Char(c)));
        }
        assert_eq!(menu.on_key(key(KeyCode::Enter)), AskUserOutcome::None);
        assert_eq!(menu.current, 1);
        menu.on_key(key(KeyCode::Down));
        assert_eq!(menu.on_key(key(KeyCode::Enter)), AskUserOutcome::None);
        assert_eq!(menu.current, 2);
        menu.on_key(key(KeyCode::Char(' ')));
        menu.on_key(key(KeyCode::Down));
        menu.on_key(key(KeyCode::Down));
        // Typing on the Other slot ticks it and opens a new slot when filled.
        menu.on_key(key(KeyCode::Char('z')));
        assert_eq!(menu.questions[2].others.len(), 2);
        let outcome = menu.on_key(key(KeyCode::Enter));
        assert_eq!(
            outcome,
            AskUserOutcome::Answered(vec!["Ada".into(), "blue".into(), "[\"a\", \"z\"]".into()])
        );
    }
}
