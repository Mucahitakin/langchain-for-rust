//! `/scrollbar`, `/timestamps` and `/line-numbers`: Python's
//! `_toggle_scrollbar`, `_toggle_message_timestamp_footers`,
//! `_toggle_diff_line_numbers`, `_save_ui_bool_result` and
//! `format_message_timestamp`.

use super::{App, Effect, Entry, Severity};

/// One of the `[ui]` toggles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiToggle {
    /// `/scrollbar`.
    Scrollbar,
    /// `/timestamps`.
    Timestamps,
    /// `/line-numbers`.
    LineNumbers,
}

impl UiToggle {
    /// The `[ui]` key.
    pub fn toml_key(self) -> &'static str {
        match self {
            Self::Scrollbar => "show_scrollbar",
            Self::Timestamps => "show_message_timestamps",
            Self::LineNumbers => "show_diff_line_numbers",
        }
    }

    /// The manifest option.
    pub fn option_key(self) -> &'static str {
        match self {
            Self::Scrollbar => "display.show_scrollbar",
            Self::Timestamps => "display.show_message_timestamps",
            Self::LineNumbers => "display.show_diff_line_numbers",
        }
    }

    fn failure_message(self) -> &'static str {
        match self {
            Self::Scrollbar => "Scrollbar toggled for this session but could not be saved.",
            Self::Timestamps => "Timestamps toggled for this session but could not be saved.",
            Self::LineNumbers => {
                "Diff line numbers toggled for this session but could not be saved."
            }
        }
    }
}

/// Python's `_TIMESTAMP_FOOTER_EXCLUDED_TYPES` (app, summarization,
/// reasoning and tool-group messages) plus the banner: no footer.
pub fn has_timestamp_footer(entry: &Entry) -> bool {
    !matches!(
        entry,
        Entry::Welcome
            | Entry::App(_)
            | Entry::AppMarkdown(_)
            | Entry::Help(_)
            | Entry::Reasoning { .. }
    )
}

/// Whether a POSIX `t_fmt` (the `%X` of a locale) renders 13:00 as `13`.
#[cfg_attr(any(windows, target_os = "macos"), allow(dead_code))]
pub fn posix_time_format_is_24_hour(t_fmt: &str) -> bool {
    let mut chars = t_fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            continue;
        }
        // Skip glibc's `E`/`O` modifiers and flags.
        while chars.peek().is_some_and(|c| matches!(c, 'E' | 'O' | '-' | '_' | '0' | '^' | '#')) {
            chars.next();
        }
        match chars.next() {
            Some('H' | 'k' | 'T' | 'R') => return true,
            Some('I' | 'l' | 'r') => return false,
            _ => {}
        }
    }
    true
}

/// Whether a Windows `LOCALE_STIMEFORMAT` picture (`sTimeFormat`) renders
/// 13:00 as `13`: `H` is the 24-hour hour, `h` the 12-hour one.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn windows_time_format_is_24_hour(picture: &str) -> bool {
    let mut quoted = false;
    for c in picture.chars() {
        match c {
            '\'' => quoted = !quoted,
            'H' if !quoted => return true,
            'h' if !quoted => return false,
            _ => {}
        }
    }
    true
}

/// Python's `macos_force_24_hour_time`.
#[cfg(target_os = "macos")]
fn macos_force_24_hour_time() -> Option<bool> {
    let output = std::process::Command::new("/usr/bin/defaults")
        .args(["read", "-g", "AppleICUForce24HourTime"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim() == "1")
}

/// Python's `uses_24_hour_clock`, resolved once: macOS's
/// `AppleICUForce24HourTime` (24-hour when unset), elsewhere the user
/// locale's time format (`%X` after `setlocale(LC_TIME, "")`): the
/// `sTimeFormat` the Windows C runtime reads, or the `LC_TIME` locale's
/// `t_fmt`. 24-hour when nothing can be read, like Python.
pub fn uses_24_hour_clock() -> bool {
    static CLOCK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CLOCK.get_or_init(probe_24_hour_clock)
}

#[cfg(target_os = "macos")]
fn probe_24_hour_clock() -> bool {
    macos_force_24_hour_time().unwrap_or(true)
}

#[cfg(windows)]
fn probe_24_hour_clock() -> bool {
    windows_registry::CURRENT_USER
        .open(r"Control Panel\International")
        .and_then(|key| key.get_string("sTimeFormat"))
        .map_or(true, |picture| windows_time_format_is_24_hour(&picture))
}

#[cfg(not(any(windows, target_os = "macos")))]
fn probe_24_hour_clock() -> bool {
    match std::process::Command::new("locale").arg("t_fmt").output() {
        Ok(output) if output.status.success() => {
            posix_time_format_is_24_hour(String::from_utf8_lossy(&output.stdout).trim())
        }
        _ => true,
    }
}

/// Python's `format_message_timestamp`: the time of day for today, the date
/// before it otherwise.
pub fn format_message_timestamp(
    timestamp: chrono::DateTime<chrono::Local>,
    now: chrono::DateTime<chrono::Local>,
    twenty_four_hour: bool,
) -> String {
    use chrono::Timelike;
    let time = if twenty_four_hour {
        timestamp.format("%H:%M:%S").to_string()
    } else {
        let hour = match timestamp.hour() % 12 {
            0 => 12,
            h => h,
        };
        format!("{hour}:{} {}", timestamp.format("%M:%S"), timestamp.format("%p"))
    };
    if timestamp.date_naive() == now.date_naive() {
        return time;
    }
    format!("{} {}, {time}", timestamp.format("%b"), timestamp.format("%-d"))
}

impl App {
    /// Flips a `[ui]` toggle for the session and saves it.
    pub(super) fn toggle_ui(&mut self, toggle: UiToggle) -> Vec<Effect> {
        let value = match toggle {
            UiToggle::Scrollbar => {
                self.show_scrollbar = !self.show_scrollbar;
                self.show_scrollbar
            }
            UiToggle::Timestamps => {
                self.show_timestamps = !self.show_timestamps;
                self.show_timestamps
            }
            UiToggle::LineNumbers => {
                self.show_diff_line_numbers = !self.show_diff_line_numbers;
                self.show_diff_line_numbers
            }
        };
        vec![Effect::SaveUiBool { toggle, value }]
    }

    /// The preference was written (`Ok`: a repair message), Python's
    /// `_ConfigWriteResult` toast, then the toggle's own notice.
    pub(super) fn ui_bool_saved(
        &mut self,
        toggle: UiToggle,
        result: Result<Option<String>, String>,
        verdict: &crate::tui::runtime::ManagedVerdict,
    ) -> Vec<Effect> {
        match result {
            Err(error) => {
                self.notify(format!("{} ({error})", toggle.failure_message()), Severity::Error, 6);
            }
            Ok(repair) => {
                let message = if let Some(note) = &verdict.note {
                    Some(format!("Preference saved, but {note}"))
                } else if verdict.decided {
                    Some("Preference saved, but managed config remains effective.".to_owned())
                } else if verdict.rejected {
                    Some(
                        "Preference saved. A managed policy for this option was rejected as \
                         malformed and is not being applied."
                            .to_owned(),
                    )
                } else {
                    repair
                };
                if let Some(message) = message {
                    self.notify(message, Severity::Warning, 6);
                }
            }
        }
        let text = match toggle {
            UiToggle::Scrollbar => {
                format!("Chat scrollbar {}.", if self.show_scrollbar { "shown" } else { "hidden" })
            }
            UiToggle::Timestamps => format!(
                "Message timestamps {}.",
                if self.show_timestamps { "shown" } else { "hidden" }
            ),
            UiToggle::LineNumbers => format!(
                "Line numbers {} for new diffs.",
                if self.show_diff_line_numbers { "shown" } else { "hidden" }
            ),
        };
        self.notify(text, Severity::Information, 5);
        Vec::new()
    }

    /// The footer of an entry, when timestamps are shown.
    pub fn timestamp_footer(&self, index: usize) -> Option<String> {
        if !self.show_timestamps {
            return None;
        }
        let entry = self.entries.get(index)?;
        if !has_timestamp_footer(entry) {
            return None;
        }
        let time = (*self.entry_times.get(index)?)?;
        Some(format_message_timestamp(time, chrono::Local::now(), self.twenty_four_hour))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn timestamps_format_like_python() {
        let now = chrono::Local.with_ymd_and_hms(2026, 3, 4, 15, 0, 0).single().unwrap();
        let today = chrono::Local.with_ymd_and_hms(2026, 3, 4, 13, 5, 9).single().unwrap();
        assert_eq!(format_message_timestamp(today, now, true), "13:05:09");
        assert_eq!(format_message_timestamp(today, now, false), "1:05:09 PM");
        let earlier = chrono::Local.with_ymd_and_hms(2026, 2, 7, 0, 1, 2).single().unwrap();
        assert_eq!(format_message_timestamp(earlier, now, false), "Feb 7, 12:01:02 AM");
        assert!(posix_time_format_is_24_hour("%H:%M:%S"));
        assert!(posix_time_format_is_24_hour("%T"));
        assert!(!posix_time_format_is_24_hour("%r"));
        assert!(!posix_time_format_is_24_hour("%I:%M:%S %p"));
        assert!(posix_time_format_is_24_hour("%OH時%OM分"));
        assert!(windows_time_format_is_24_hour("HH:mm:ss"));
        assert!(!windows_time_format_is_24_hour("h:mm:ss tt"));
        assert!(!windows_time_format_is_24_hour("'H'h:mm"));
    }
}
