//! The prompt editor, Python's `ChatInput` with its `TextArea`: a
//! multi-line buffer, the `!`/`!!`/`/` modes of `MODE_PREFIXES`, and the
//! history navigation of `tui/widgets/history.py`.

/// The input mode, Python's `ChatInput.mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputMode {
    /// A prompt for the agent.
    #[default]
    Normal,
    /// `!`: a shell command whose output joins the model context.
    Shell,
    /// `!!`: a shell command kept out of the model context.
    ShellIncognito,
    /// `/`: a slash command.
    Command,
}

impl InputMode {
    /// Python's `MODE_PREFIXES`.
    pub fn prefix(self) -> &'static str {
        match self {
            Self::Normal => "",
            Self::Shell => "!",
            Self::ShellIncognito => "!!",
            Self::Command => "/",
        }
    }

    /// Python's `MODE_DISPLAY_GLYPHS`; `>` in normal mode.
    pub fn glyph(self) -> &'static str {
        match self {
            Self::Normal => ">",
            Self::Shell | Self::ShellIncognito => "$",
            Self::Command => "/",
        }
    }
}

/// Python's `detect_mode_prefix`: the longest trigger the text starts with.
pub fn detect_mode_prefix(text: &str) -> Option<(&'static str, InputMode)> {
    if text.starts_with("!!") {
        Some(("!!", InputMode::ShellIncognito))
    } else if text.starts_with('!') {
        Some(("!", InputMode::Shell))
    } else if text.starts_with('/') {
        Some(("/", InputMode::Command))
    } else {
        None
    }
}

/// A multi-line text buffer with a cursor (as a character offset).
#[derive(Debug, Clone, Default)]
pub struct Editor {
    chars: Vec<char>,
    cursor: usize,
    /// The input mode.
    pub mode: InputMode,
    undo: Vec<(Vec<char>, usize, InputMode)>,
}

impl Editor {
    /// The text without the mode prefix.
    pub fn text(&self) -> String {
        self.chars.iter().collect()
    }

    /// Cursor offset in characters.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// No text.
    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    fn snapshot(&mut self) {
        self.undo.push((self.chars.clone(), self.cursor, self.mode));
        if self.undo.len() > 100 {
            self.undo.remove(0);
        }
    }

    /// Replaces the text, cursor at the end.
    pub fn set_text(&mut self, text: &str) {
        self.snapshot();
        self.chars = text.chars().collect();
        self.cursor = self.chars.len();
    }

    /// Replaces the text with a submitted value: its mode prefix selects the
    /// mode, as Python's history recall does.
    pub fn set_value(&mut self, value: &str) {
        self.snapshot();
        match detect_mode_prefix(value) {
            Some((prefix, mode)) => {
                self.mode = mode;
                self.chars = value[prefix.len()..].chars().collect();
            }
            None => {
                self.mode = InputMode::Normal;
                self.chars = value.chars().collect();
            }
        }
        self.cursor = self.chars.len();
    }

    /// Clears the text and mode.
    pub fn clear(&mut self) {
        if !self.chars.is_empty() || self.mode != InputMode::Normal {
            self.snapshot();
        }
        self.chars.clear();
        self.cursor = 0;
        self.mode = InputMode::Normal;
    }

    /// `ctrl+z`.
    pub fn undo(&mut self) -> bool {
        match self.undo.pop() {
            Some((chars, cursor, mode)) => {
                self.chars = chars;
                self.cursor = cursor.min(self.chars.len());
                self.mode = mode;
                true
            }
            None => false,
        }
    }

    /// Types a character, switching mode for a trigger at the start, as
    /// Python's `handle_mode_prefix_keystroke`.
    pub fn type_char(&mut self, c: char) {
        if self.cursor == 0 {
            let trigger = match (c, self.mode) {
                ('/', InputMode::Command) => None,
                ('!', InputMode::Shell) => Some(InputMode::ShellIncognito),
                ('!', InputMode::ShellIncognito) => None,
                ('!', _) => Some(InputMode::Shell),
                ('/', _) => Some(InputMode::Command),
                _ => None,
            };
            if let Some(mode) = trigger {
                self.snapshot();
                self.mode = mode;
                return;
            }
        }
        self.insert(&c.to_string());
    }

    /// Inserts text at the cursor.
    pub fn insert(&mut self, text: &str) {
        self.snapshot();
        let new: Vec<char> = text.chars().filter(|c| *c != '\r').collect();
        let n = new.len();
        self.chars.splice(self.cursor..self.cursor, new);
        self.cursor += n;
    }

    /// `backspace`; in a mode with no text it returns to normal mode.
    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            if self.mode != InputMode::Normal && self.chars.is_empty() {
                self.snapshot();
                self.mode = InputMode::Normal;
            }
            return;
        }
        self.snapshot();
        self.cursor -= 1;
        self.chars.remove(self.cursor);
    }

    /// `delete`.
    pub fn delete(&mut self) {
        if self.cursor < self.chars.len() {
            self.snapshot();
            self.chars.remove(self.cursor);
        }
    }

    /// There is text right of the cursor (Python's `ctrl+d` test).
    pub fn has_text_after_cursor(&self) -> bool {
        self.cursor < self.chars.len()
    }

    /// `left`.
    pub fn left(&mut self) {
        self.cursor = self.cursor.saturating_sub(1);
    }

    /// `right`.
    pub fn right(&mut self) {
        self.cursor = (self.cursor + 1).min(self.chars.len());
    }

    fn line_start(&self, at: usize) -> usize {
        self.chars[..at].iter().rposition(|c| *c == '\n').map_or(0, |p| p + 1)
    }

    fn line_end(&self, at: usize) -> usize {
        self.chars[at..].iter().position(|c| *c == '\n').map_or(self.chars.len(), |p| at + p)
    }

    /// `home`.
    pub fn home(&mut self) {
        self.cursor = self.line_start(self.cursor);
    }

    /// `end`.
    pub fn end(&mut self) {
        self.cursor = self.line_end(self.cursor);
    }

    /// `(row, column)` of the cursor.
    pub fn cursor_location(&self) -> (usize, usize) {
        let row = self.chars[..self.cursor].iter().filter(|c| **c == '\n').count();
        (row, self.cursor - self.line_start(self.cursor))
    }

    /// Number of lines.
    pub fn line_count(&self) -> usize {
        self.chars.iter().filter(|c| **c == '\n').count() + 1
    }

    /// Cursor on the first line.
    pub fn on_first_row(&self) -> bool {
        self.cursor_location().0 == 0
    }

    /// Cursor on the last line.
    pub fn on_last_row(&self) -> bool {
        self.cursor_location().0 + 1 == self.line_count()
    }

    /// `up` within the text.
    pub fn up(&mut self) {
        let start = self.line_start(self.cursor);
        if start == 0 {
            return;
        }
        let col = self.cursor - start;
        let prev_start = self.line_start(start - 1);
        self.cursor = (prev_start + col).min(start - 1);
    }

    /// `down` within the text.
    pub fn down(&mut self) {
        let end = self.line_end(self.cursor);
        if end >= self.chars.len() {
            return;
        }
        let col = self.cursor - self.line_start(self.cursor);
        let next_start = end + 1;
        self.cursor = (next_start + col).min(self.line_end(next_start));
    }

    /// `ctrl+left`.
    pub fn word_left(&mut self) {
        while self.cursor > 0 && self.chars[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
        }
        while self.cursor > 0 && !self.chars[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
        }
    }

    /// `ctrl+right`.
    pub fn word_right(&mut self) {
        let n = self.chars.len();
        while self.cursor < n && self.chars[self.cursor].is_whitespace() {
            self.cursor += 1;
        }
        while self.cursor < n && !self.chars[self.cursor].is_whitespace() {
            self.cursor += 1;
        }
    }

    /// `ctrl+w`: deletes the word left of the cursor.
    pub fn delete_word_left(&mut self) {
        let end = self.cursor;
        self.word_left();
        if self.cursor < end {
            let start = self.cursor;
            self.cursor = end;
            self.snapshot();
            self.chars.drain(start..end);
            self.cursor = start;
        }
    }

    /// `ctrl+u`: deletes to the start of the line.
    pub fn delete_to_line_start(&mut self) {
        let start = self.line_start(self.cursor);
        if start < self.cursor {
            self.snapshot();
            self.chars.drain(start..self.cursor);
            self.cursor = start;
        }
    }

    /// `ctrl+k`: deletes to the end of the line.
    pub fn delete_to_line_end(&mut self) {
        let end = self.line_end(self.cursor);
        if end > self.cursor {
            self.snapshot();
            self.chars.drain(self.cursor..end);
        }
    }

    /// Python's `_completion_text_and_cursor`: text with the mode prefix and
    /// the cursor shifted by it.
    pub fn completion_text_and_cursor(&self) -> (String, usize) {
        let prefix = self.mode.prefix();
        (format!("{prefix}{}", self.text()), self.cursor + prefix.chars().count())
    }

    /// The value to submit, Python's `_submit_value`: stripped, with the mode
    /// prefix; `None` when empty.
    pub fn submit_value(&self) -> Option<(String, InputMode)> {
        let value = self.text().trim().to_owned();
        if value.is_empty() {
            return None;
        }
        let mut mode = self.mode;
        if mode == InputMode::Normal
            && let Some((_, detected)) = detect_mode_prefix(&value)
        {
            mode = detected;
        }
        let prefix = mode.prefix();
        let value = if !prefix.is_empty() && !value.starts_with(prefix) {
            format!("{prefix}{value}")
        } else {
            value
        };
        Some((value, mode))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn bang_bang_enters_incognito() {
        let mut e = Editor::default();
        e.type_char('!');
        assert_eq!(e.mode, InputMode::Shell);
        e.type_char('!');
        assert_eq!(e.mode, InputMode::ShellIncognito);
        e.type_char('l');
        e.type_char('s');
        assert_eq!(e.submit_value().unwrap(), ("!!ls".to_owned(), InputMode::ShellIncognito));
        e.clear();
        e.type_char('/');
        assert_eq!(e.mode, InputMode::Command);
        e.backspace();
        assert_eq!(e.mode, InputMode::Normal);
    }

    #[test]
    fn multiline_rows() {
        let mut e = Editor::default();
        e.insert("ab\ncd");
        assert!(e.on_last_row());
        e.up();
        assert_eq!(e.cursor_location(), (0, 2));
        assert!(e.on_first_row());
    }
}
