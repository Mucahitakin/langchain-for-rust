//! Ctrl+R prompt history search: Python's inline `PromptSearchPanel`
//! (`tui/widgets/prompt_search.py`) and its key handling on `ChatInput`
//! (`open_prompt_search`, `_handle_prompt_search_key`).

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use crate::tui::glyphs::TuiGlyphs;
use crate::tui::history::History;
use crate::tui::input::Editor;
use crate::tui::theme;

/// Python's `PROMPT_SEARCH_MAX_ROWS`.
pub const MAX_ROWS: usize = 5;

/// Python's `History.recent_prompts`: unique prompts, newest first.
pub fn recent_prompts(history: &History, max_entries: usize) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    history
        .entries()
        .iter()
        .rev()
        .filter(|e| seen.insert((*e).clone()))
        .take(max_entries)
        .cloned()
        .collect()
}

/// Python's `prompt_title`: the first non-empty line.
pub fn prompt_title(prompt: &str) -> String {
    let first = prompt.lines().map(str::trim).find(|l| !l.is_empty());
    let title = first.map_or_else(|| prompt.trim().to_owned(), str::to_owned);
    if title.is_empty() { "(empty prompt)".into() } else { title }
}

/// Python's `filter_prompts`: case-insensitive substring.
pub fn filter_prompts(prompts: &[String], query: &str) -> Vec<String> {
    let needle = query.trim().to_lowercase();
    if needle.is_empty() {
        return prompts.to_vec();
    }
    prompts.iter().filter(|p| p.to_lowercase().contains(&needle)).cloned().collect()
}

/// Python's `prompt_search_hint`.
pub fn hint(glyphs: &TuiGlyphs, has_matches: bool) -> String {
    let sep = format!("  {}  ", glyphs.bullet);
    let mut hints = vec!["Ctrl+R full view".to_owned(), "Esc cancel".to_owned()];
    if has_matches {
        hints.splice(
            0..0,
            [
                format!("{}/{} navigate", glyphs.arrow_up, glyphs.arrow_down),
                "Tab/Enter insert".to_owned(),
            ],
        );
    }
    hints.join(&sep)
}

/// The open search.
#[derive(Debug, Clone)]
pub struct PromptSearch {
    /// The draft when the search opened (restored on cancel).
    pub draft: String,
    /// The prompt snapshot, newest first.
    pub prompts: Vec<String>,
    /// The query field.
    pub query: Editor,
    /// The selected match.
    pub index: usize,
}

/// What a key did to the search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchOutcome {
    /// Still open.
    Open,
    /// Closed; restore the draft.
    Cancel,
    /// Closed; replace the draft with this prompt.
    Insert(String),
    /// Nothing matches (Python rings the bell).
    Bell,
}

impl PromptSearch {
    /// Python's `open_prompt_search`: the query starts as the draft.
    pub fn open(draft: String, prompts: Vec<String>) -> Self {
        let mut query = Editor::default();
        query.insert(&draft);
        Self { draft, prompts, query, index: 0 }
    }

    /// The matches of the query.
    pub fn filtered(&self) -> Vec<String> {
        filter_prompts(&self.prompts, &self.query.text())
    }

    fn clamp(&mut self) {
        let len = self.filtered().len();
        self.index = self.index.min(len.saturating_sub(1));
    }

    /// Python's `_handle_prompt_search_key` and the query input.
    pub fn on_key(&mut self, key: crossterm::event::KeyEvent) -> SearchOutcome {
        use crossterm::event::{KeyCode, KeyModifiers};
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Esc => SearchOutcome::Cancel,
            KeyCode::Enter | KeyCode::Tab => {
                let filtered = self.filtered();
                match filtered.get(self.index) {
                    Some(prompt) => SearchOutcome::Insert(prompt.clone()),
                    None => SearchOutcome::Bell,
                }
            }
            KeyCode::Up => {
                self.index = self.index.saturating_sub(1);
                SearchOutcome::Open
            }
            KeyCode::Down => {
                let last = self.filtered().len().saturating_sub(1);
                self.index = (self.index + 1).min(last);
                SearchOutcome::Open
            }
            // Python's `AbandonSearch` on Backspace in an empty query.
            KeyCode::Backspace if self.query.is_empty() => SearchOutcome::Cancel,
            KeyCode::Backspace if ctrl || alt => {
                self.query.delete_word_left();
                self.clamp();
                SearchOutcome::Open
            }
            KeyCode::Backspace => {
                self.query.backspace();
                self.clamp();
                SearchOutcome::Open
            }
            KeyCode::Left => {
                self.query.left();
                SearchOutcome::Open
            }
            KeyCode::Right => {
                self.query.right();
                SearchOutcome::Open
            }
            KeyCode::Char(c) if !ctrl => {
                self.query.insert(&c.to_string());
                self.index = 0;
                SearchOutcome::Open
            }
            _ => SearchOutcome::Open,
        }
    }

    /// The panel rows: the query, up to [`MAX_ROWS`] titles around the
    /// selection (or the empty message), and the hint.
    pub fn lines(&self, glyphs: &TuiGlyphs, history_error: Option<&str>) -> Vec<Line<'static>> {
        let filtered = self.filtered();
        let mut lines = vec![Line::from(vec![
            Span::styled(" ", Style::default()),
            Span::raw(self.query.text()),
            Span::styled("▏", theme::dim()),
        ])];
        if filtered.is_empty() {
            let empty = if self.prompts.is_empty() {
                history_error.map_or(
                    "No prompts yet. Submitted prompts appear here.".to_owned(),
                    str::to_owned,
                )
            } else {
                "No matching prompts.".to_owned()
            };
            lines.push(Line::styled(format!(" {empty}"), theme::dim()));
        } else {
            let start = self
                .index
                .saturating_sub(MAX_ROWS - 1)
                .min(filtered.len().saturating_sub(MAX_ROWS));
            for (i, prompt) in filtered.iter().enumerate().skip(start).take(MAX_ROWS) {
                let line = Line::styled(format!(" {}", prompt_title(prompt)), theme::bold());
                lines.push(if i == self.index {
                    line.style(
                        Style::default()
                            .bg(theme::primary())
                            .fg(Color::Black)
                            .add_modifier(Modifier::BOLD),
                    )
                } else {
                    line
                });
            }
        }
        lines.push(Line::styled(
            format!(" {}", hint(glyphs, !filtered.is_empty())),
            theme::dim().add_modifier(Modifier::ITALIC),
        ));
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_and_titles() {
        let prompts = vec!["\n fix the bug\nmore".to_owned(), "Write tests".to_owned()];
        assert_eq!(prompt_title(&prompts[0]), "fix the bug");
        assert_eq!(filter_prompts(&prompts, " TESTS "), vec!["Write tests".to_owned()]);
        assert_eq!(prompt_title("  "), "(empty prompt)");
    }
}
