//! `/theme`: Python's `ThemeSelectorScreen` and `_show_theme_selector`.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{App, Effect, Modal, Severity};
use crate::tui::theme::{Palette, set_palette};

/// The open theme picker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThemePicker {
    /// The highlighted row.
    pub index: usize,
    /// The theme when the picker opened (`(current)` badge, Esc target).
    pub original: String,
    /// Registry keys instead of labels (`N`).
    pub show_keys: bool,
    /// The `[ui.terminal_themes]` default (`(default)` badge).
    pub terminal_default: Option<String>,
    /// A `T` save made in this picker: Esc keeps it.
    pub session_terminal_default: Option<String>,
}

impl App {
    /// Applies a registered theme to everything drawn.
    pub(super) fn apply_theme(&mut self, name: &str) -> bool {
        let Some((_, entry)) = self.themes.entries().iter().find(|(key, _)| key == name) else {
            return false;
        };
        set_palette(Palette::of(entry));
        self.theme = name.to_owned();
        true
    }

    /// `/theme`.
    pub(super) fn theme_command(&mut self) -> Vec<Effect> {
        let index =
            self.themes.entries().iter().position(|(key, _)| *key == self.theme).unwrap_or(0);
        self.modal = Some(Modal::Theme(ThemePicker {
            index,
            original: self.theme.clone(),
            show_keys: false,
            terminal_default: self.config.terminal_default.clone(),
            session_terminal_default: None,
        }));
        Vec::new()
    }

    /// The picker rows, Python's `_format_option`.
    pub fn theme_rows(&self, picker: &ThemePicker) -> Vec<String> {
        self.themes
            .entries()
            .iter()
            .map(|(name, entry)| {
                let mut text = if picker.show_keys { name.clone() } else { entry.label.clone() };
                let mut suffixes = Vec::new();
                if *name == picker.original {
                    suffixes.push("current");
                }
                if picker.terminal_default.as_deref() == Some(name) {
                    suffixes.push("default");
                }
                if !suffixes.is_empty() {
                    text = format!("{text} ({})", suffixes.join(", "));
                }
                text
            })
            .collect()
    }

    /// Picker keys.
    pub(super) fn theme_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(Modal::Theme(picker)) = &self.modal else { return Vec::new() };
        let mut picker = picker.clone();
        let count = self.themes.entries().len().max(1);
        let back_tab = key.code == KeyCode::BackTab
            || (key.code == KeyCode::Tab && key.modifiers.contains(KeyModifiers::SHIFT));
        let moved = match key.code {
            KeyCode::Up => Some((picker.index + count - 1) % count),
            KeyCode::BackTab => Some((picker.index + count - 1) % count),
            KeyCode::Tab if back_tab => Some((picker.index + count - 1) % count),
            KeyCode::Down | KeyCode::Tab => Some((picker.index + 1) % count),
            _ => None,
        };
        if let Some(index) = moved {
            picker.index = index;
            // Python previews the highlighted theme.
            if let Some((name, _)) = self.themes.entries().get(index).cloned() {
                self.apply_theme(&name);
            }
            self.modal = Some(Modal::Theme(picker));
            return Vec::new();
        }
        match key.code {
            KeyCode::Enter => {
                self.modal = None;
                let Some((name, _)) = self.themes.entries().get(picker.index).cloned() else {
                    return Vec::new();
                };
                self.apply_theme(&name);
                vec![Effect::SaveTheme(name)]
            }
            KeyCode::Esc => {
                self.modal = None;
                let target = picker.session_terminal_default.unwrap_or(picker.original);
                self.apply_theme(&target);
                Vec::new()
            }
            KeyCode::Char('n' | 'N') => {
                picker.show_keys = !picker.show_keys;
                self.modal = Some(Modal::Theme(picker));
                Vec::new()
            }
            KeyCode::Char('t' | 'T') => {
                let Some(term_program) = self.config.term_program.clone() else {
                    self.notify(
                        "TERM_PROGRAM is unset; can't set a per-terminal default. Set the \
                         [ui].theme directly with Enter.",
                        Severity::Warning,
                        6,
                    );
                    return Vec::new();
                };
                let Some((name, _)) = self.themes.entries().get(picker.index).cloned() else {
                    return Vec::new();
                };
                picker.session_terminal_default = Some(name.clone());
                self.modal = Some(Modal::Theme(picker));
                vec![Effect::SaveTerminalTheme { term_program, name }]
            }
            _ => Vec::new(),
        }
    }

    /// The `[ui].theme` write finished (Python's `_persist`).
    pub(super) fn on_theme_saved(&mut self, result: Result<Option<String>, String>) -> Vec<Effect> {
        match result {
            Ok(Some(repair)) => self.notify(repair, Severity::Information, 6),
            Ok(None) => {}
            Err(error) => self.notify(
                format!("Theme applied for this session but could not be saved. ({error})"),
                Severity::Error,
                6,
            ),
        }
        Vec::new()
    }

    /// The `[ui.terminal_themes]` write finished.
    pub(super) fn on_terminal_theme_saved(
        &mut self,
        term_program: String,
        name: String,
        result: Result<Option<String>, String>,
    ) -> Vec<Effect> {
        match result {
            Err(error) => {
                // Python's `_discard_failed_terminal_default_save`.
                if let Some(Modal::Theme(picker)) = &mut self.modal
                    && picker.session_terminal_default.as_deref() == Some(name.as_str())
                {
                    picker.session_terminal_default = None;
                }
                self.notify(
                    format!("Could not save terminal mapping. ({error})"),
                    Severity::Error,
                    6,
                );
            }
            Ok(repair) => {
                if let Some(repair) = repair {
                    self.notify(repair, Severity::Information, 6);
                }
                if let Some(Modal::Theme(picker)) = &mut self.modal {
                    picker.terminal_default = Some(name.clone());
                }
                self.config.terminal_default = Some(name.clone());
                self.notify(
                    format!("Set '{name}' as the default for {term_program}."),
                    Severity::Information,
                    4,
                );
            }
        }
        Vec::new()
    }

    /// Python's `/reload` theme step: the refreshed registry, then the saved
    /// preference applied when it changed; the label switched to.
    pub(super) fn reload_theme_from(
        &mut self,
        themes: Option<(crate::configuration::ThemeRegistry, String)>,
    ) -> Option<String> {
        let (registry, preferred) = themes?;
        self.themes = registry;
        if preferred == self.theme {
            // Re-apply: the registry colors may have changed.
            let current = self.theme.clone();
            self.apply_theme(&current);
            return None;
        }
        if !self.apply_theme(&preferred) {
            return None;
        }
        self.themes
            .entries()
            .iter()
            .find(|(key, _)| *key == preferred)
            .map(|(_, entry)| entry.label.clone())
    }
}
