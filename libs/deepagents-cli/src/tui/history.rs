//! Prompt history, Python's `HistoryManager` of `tui/widgets/history.py`:
//! a JSON-lines file, appended to, compacted at twice the limit.

use std::io::Write;
use std::path::PathBuf;

/// Python's `json.dumps` of a string (`ensure_ascii=True`).
pub fn json_dumps_str(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
            c => {
                let mut units = [0_u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
    out
}

/// Submitted prompts with up/down navigation.
#[derive(Debug)]
pub struct History {
    file: Option<PathBuf>,
    max_entries: usize,
    entries: Vec<String>,
    current_index: Option<usize>,
    temp_input: String,
    query: String,
}

impl History {
    /// History kept in `file` (`None` keeps it in memory), at most
    /// `max_entries` navigable.
    pub fn new(file: Option<PathBuf>, max_entries: usize) -> Self {
        let mut entries = Vec::new();
        if let Some(path) = &file
            && let Ok(text) = std::fs::read_to_string(path)
        {
            for line in text.lines() {
                let line = line.trim_end_matches(['\n', '\r']);
                if line.is_empty() {
                    continue;
                }
                let entry = match serde_json::from_str::<serde_json::Value>(line) {
                    Ok(serde_json::Value::String(s)) => s,
                    Ok(other) => crate::tui::text::py_str(&other),
                    Err(_) => line.to_owned(),
                };
                entries.push(entry);
            }
        }
        let skip = entries.len().saturating_sub(max_entries);
        entries.drain(..skip);
        Self {
            file,
            max_entries,
            entries,
            current_index: None,
            temp_input: String::new(),
            query: String::new(),
        }
    }

    /// The navigable bound (Python's `max_entries`).
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// The entries, oldest first.
    pub fn entries(&self) -> &[String] {
        &self.entries
    }

    fn append_to_file(&self, text: &str) {
        let Some(path) = &self.file else { return };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{}", json_dumps_str(text));
        }
    }

    fn compact(&self) {
        let Some(path) = &self.file else { return };
        let body: String =
            self.entries.iter().map(|e| format!("{}\n", json_dumps_str(e))).collect();
        let _ = std::fs::write(path, body);
    }

    /// Python's `add`.
    pub fn add(&mut self, text: &str) {
        let text = text.trim();
        if text.is_empty() || (text.starts_with('/') && !text.to_lowercase().starts_with("/skill:"))
        {
            return;
        }
        if self.entries.last().is_some_and(|last| last == text) {
            return;
        }
        self.entries.push(text.to_owned());
        self.append_to_file(text);
        if self.entries.len() > self.max_entries * 2 {
            let skip = self.entries.len() - self.max_entries;
            self.entries.drain(..skip);
            self.compact();
        }
        self.reset_navigation();
    }

    /// Python's `get_previous`.
    pub fn previous(&mut self, current_input: &str, query: &str) -> Option<String> {
        if self.entries.is_empty() {
            return None;
        }
        let start = match self.current_index {
            Some(index) => index,
            None => {
                self.temp_input = current_input.to_owned();
                self.query = query.trim().to_lowercase();
                self.current_index = Some(self.entries.len());
                self.entries.len()
            }
        };
        for i in (0..start).rev() {
            if self.query.is_empty() || self.entries[i].to_lowercase().contains(&self.query) {
                self.current_index = Some(i);
                return Some(self.entries[i].clone());
            }
        }
        None
    }

    /// Python's `get_next`.
    pub fn next_entry(&mut self) -> Option<String> {
        let current = self.current_index?;
        for i in current + 1..self.entries.len() {
            if self.query.is_empty() || self.entries[i].to_lowercase().contains(&self.query) {
                self.current_index = Some(i);
                return Some(self.entries[i].clone());
            }
        }
        let result = std::mem::take(&mut self.temp_input);
        self.reset_navigation();
        Some(result)
    }

    /// Python's `in_history`.
    pub fn in_history(&self) -> bool {
        self.current_index.is_some()
    }

    /// Python's `reset_navigation`.
    pub fn reset_navigation(&mut self) {
        self.current_index = None;
        self.temp_input.clear();
        self.query.clear();
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn navigation_like_python() {
        let mut h = History::new(None, 100);
        h.add("first");
        h.add("/help");
        h.add("second");
        h.add("second");
        assert_eq!(h.entries(), ["first", "second"]);
        assert_eq!(h.previous("draft", "").as_deref(), Some("second"));
        assert_eq!(h.previous("ignored", "").as_deref(), Some("first"));
        assert_eq!(h.previous("ignored", ""), None);
        assert_eq!(h.next_entry().as_deref(), Some("second"));
        assert_eq!(h.next_entry().as_deref(), Some("draft"));
        assert!(!h.in_history());
    }

    #[test]
    fn dumps_ascii() {
        assert_eq!(json_dumps_str("é\"\n"), "\"\\u00e9\\\"\\n\"");
        assert_eq!(json_dumps_str("😀"), "\"\\ud83d\\ude00\"");
    }
}
