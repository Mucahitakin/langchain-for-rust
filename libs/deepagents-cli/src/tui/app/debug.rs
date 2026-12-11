//! The Debug Console: Python's `DebugConsoleScreen`
//! (`tui/widgets/debug_console.py`) and `_build_debug_snapshot`.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{App, Effect, Entry, Modal, Severity};
use crate::tui::debug_buffer::{self, LogRecord};

/// A level filter: label and value (Python's `FilterValue`).
pub type FilterOption = (&'static str, &'static str);

const BASE_FILTER_OPTIONS: [FilterOption; 9] = [
    ("All", "all"),
    ("INFO", "min:INFO"),
    ("WARNING", "min:WARNING"),
    ("ERROR", "min:ERROR"),
    ("CRITICAL", "min:CRITICAL"),
    ("Only INFO", "only:INFO"),
    ("Only WARNING", "only:WARNING"),
    ("Only ERROR", "only:ERROR"),
    ("Only CRITICAL", "only:CRITICAL"),
];

/// Python's `_filter_options`: the DEBUG options only when DEBUG records
/// are retained.
pub fn filter_options() -> Vec<FilterOption> {
    if !debug_buffer::debug_records_enabled() {
        return BASE_FILTER_OPTIONS.to_vec();
    }
    let mut options = vec![BASE_FILTER_OPTIONS[0], ("DEBUG", "min:DEBUG")];
    options.extend_from_slice(&BASE_FILTER_OPTIONS[1..5]);
    options.push(("Only DEBUG", "only:DEBUG"));
    options.extend_from_slice(&BASE_FILTER_OPTIONS[5..]);
    options
}

/// Python's `_record_matches_filter`.
pub fn record_matches_filter(record: &LogRecord, filter: &str) -> bool {
    if filter == "all" {
        return true;
    }
    let Some((mode, level)) = filter.split_once(':') else { return true };
    if mode == "only" {
        return record.level == level;
    }
    debug_buffer::LOG_LEVELS
        .iter()
        .find(|(name, _)| *name == level)
        .is_none_or(|(_, threshold)| record.levelno >= *threshold)
}

/// The open console.
#[derive(Debug, Clone, Default)]
pub struct DebugConsole {
    /// The selected level filter.
    pub filter: usize,
    /// The selected log line (Enter copies it).
    pub selected: Option<usize>,
}

impl DebugConsole {
    /// The selected filter value.
    pub fn filter_value(&self) -> &'static str {
        filter_options().get(self.filter).map_or("all", |(_, v)| v)
    }
}

impl App {
    /// The log records shown: emitted since the last clear, filtered.
    pub fn debug_records(&self, console: &DebugConsole) -> Vec<LogRecord> {
        let (records, _) = debug_buffer::records_since(self.debug_cleared_upto);
        let filter = console.filter_value();
        records.into_iter().filter(|r| record_matches_filter(r, filter)).collect()
    }

    /// Python's `_build_debug_snapshot`: label and value rows.
    pub fn debug_snapshot(&self) -> Vec<(String, String)> {
        let total = self.entries.len();
        let turns = self.entries.iter().filter(|e| matches!(e, Entry::User { .. })).count();
        let messages = format!(
            "{total} {} ({total} rendered), {turns} {}",
            if total == 1 { "message" } else { "messages" },
            if turns == 1 { "turn" } else { "turns" },
        );
        let session = match self.first_invocation {
            None => "not started".to_owned(),
            Some(started) => crate::tui::text::format_duration(
                self.now.saturating_duration_since(started).as_secs() as f64,
            ),
        };
        let model = if self.model.is_empty() {
            "(not configured)".to_owned()
        } else if self.provider.is_empty() {
            self.model.clone()
        } else {
            format!("{}:{}", self.provider, self.model)
        };
        let thread =
            if self.thread_id.is_empty() { "(none)".into() } else { self.thread_id.clone() };
        let mcp = match self.config.mcp_servers.len() {
            0 => "none".to_owned(),
            n => n.to_string(),
        };
        let log = if self.config.debug {
            "in-memory only (file logging requested but unavailable)"
        } else {
            "in-memory only"
        };
        vec![
            ("Version".into(), format!("{} (non-editable)", self.config.version)),
            ("Model".into(), model),
            ("Thread".into(), thread),
            ("Messages".into(), messages),
            ("Session length".into(), session),
            ("CWD".into(), self.config.cwd.display().to_string()),
            ("Approval mode".into(), self.approval_mode.value().to_owned()),
            ("Experimental".into(), if self.config.experimental { "on" } else { "off" }.into()),
            ("Sandbox".into(), self.config.sandbox.clone().unwrap_or_else(|| "local".into())),
            ("MCP servers".into(), mcp),
            (
                "Tokens".into(),
                format!(
                    "{} in / {} out / {} req",
                    self.session_input_tokens, self.session_output_tokens, self.session_requests
                ),
            ),
            ("Debug log".into(), log.into()),
        ]
    }

    /// Python's `_open_debug_console` (`/debug`, Ctrl+\).
    pub(super) fn open_debug_console(&mut self) -> Vec<Effect> {
        self.modal = Some(Modal::DebugConsole(DebugConsole::default()));
        Vec::new()
    }

    /// Keys of the open console.
    pub(super) fn debug_console_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(Modal::DebugConsole(console)) = &mut self.modal else { return Vec::new() };
        let mut console = console.clone();
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let records = self.debug_records(&console);
        let mut effects = Vec::new();
        match key.code {
            KeyCode::Esc => {
                self.modal = None;
                return Vec::new();
            }
            KeyCode::Char('\\' | '4') if ctrl => {
                self.modal = None;
                return Vec::new();
            }
            KeyCode::Char('x' | 'l') if ctrl => {
                // Python's `action_clear_view`: the buffer keeps accruing.
                self.debug_cleared_upto = debug_buffer::total_emitted();
                console.selected = None;
            }
            KeyCode::Char('c') if !ctrl => {
                let lines: Vec<String> = records.iter().map(LogRecord::plain_line).collect();
                effects = self.copy_lines(&lines, "No visible log lines to copy");
            }
            KeyCode::Enter => {
                let line = console.selected.and_then(|i| records.get(i)).map(LogRecord::plain_line);
                effects =
                    self.copy_lines(&line.into_iter().collect::<Vec<_>>(), "No log line to copy");
            }
            KeyCode::Left | KeyCode::BackTab => {
                console.filter = console.filter.saturating_sub(1);
                console.selected = None;
            }
            KeyCode::Right | KeyCode::Tab => {
                console.filter = (console.filter + 1).min(filter_options().len() - 1);
                console.selected = None;
            }
            KeyCode::Up => {
                console.selected = match console.selected {
                    None => records.len().checked_sub(1),
                    Some(i) => Some(i.saturating_sub(1)),
                };
            }
            KeyCode::Down => {
                console.selected =
                    console.selected.map(|i| (i + 1).min(records.len().saturating_sub(1)));
            }
            _ => {}
        }
        if let Some(Modal::DebugConsole(open)) = &mut self.modal {
            *open = console;
        }
        effects
    }

    /// Python's `_copy_lines`.
    fn copy_lines(&mut self, lines: &[String], empty_message: &str) -> Vec<Effect> {
        let text = lines.join("\n");
        if text.is_empty() {
            self.notify(empty_message, Severity::Information, 2);
            return Vec::new();
        }
        self.notify("Debug log copied", Severity::Information, 2);
        vec![Effect::Copy(text)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_match_python() {
        let record = LogRecord {
            timestamp: String::new(),
            level: "WARNING".into(),
            levelno: 30,
            logger: String::new(),
            message: String::new(),
        };
        assert!(record_matches_filter(&record, "min:INFO"));
        assert!(!record_matches_filter(&record, "min:ERROR"));
        assert!(record_matches_filter(&record, "only:WARNING"));
        assert!(!record_matches_filter(&record, "only:INFO"));
    }
}
