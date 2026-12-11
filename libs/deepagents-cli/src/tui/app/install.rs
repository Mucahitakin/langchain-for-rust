//! `/install` and `/uninstall`, Python's `_handle_install_command` and
//! `_handle_uninstall_command` for an install that is not a uv tool.

use super::{App, Effect, Entry};
use crate::update::{
    BUILT_IN_EXTRAS, MODEL_PROVIDER_EXTRAS, SANDBOX_EXTRAS, STANDALONE_EXTRAS,
    UNINSTALL_METHOD_ERROR, install_extra_command, is_valid_extra_name, known_extras,
};

/// Python's `format_known_extras`.
fn format_known_extras() -> String {
    let mut lines = vec!["Available extras:".to_owned()];
    for (label, extras) in [
        ("Model providers", &MODEL_PROVIDER_EXTRAS[..]),
        ("Sandboxes", &SANDBOX_EXTRAS[..]),
        ("Other", &STANDALONE_EXTRAS[..]),
    ] {
        if extras.is_empty() {
            continue;
        }
        let mut sorted = extras.to_vec();
        sorted.sort_unstable();
        lines.push(format!("  {label}: {}", sorted.join(", ")));
    }
    lines.join("\n")
}

/// Python's `canonicalize_name`.
fn canonicalize_name(name: &str) -> String {
    let lowered = name.to_lowercase();
    let mut out = String::new();
    let mut run = false;
    for c in lowered.chars() {
        if matches!(c, '-' | '_' | '.') {
            if !run {
                out.push('-');
            }
            run = true;
        } else {
            out.push(c);
            run = false;
        }
    }
    out
}

fn last_chars(text: &str, n: usize) -> String {
    let count = text.chars().count();
    text.chars().skip(count.saturating_sub(n)).collect()
}

impl App {
    /// `/install`.
    pub(super) fn install_command(&mut self, command: &str) -> Vec<Effect> {
        let parts: Vec<&str> = command.split_whitespace().collect();
        let args = parts.get(1..).unwrap_or_default();
        let force = args.contains(&"--force");
        let package = args.contains(&"--package");
        let names: Vec<&str> = args.iter().copied().filter(|p| !p.starts_with('-')).collect();
        if names.is_empty() {
            self.mount(Entry::App(format!(
                "Usage: /install <extra> [--force]\n       /install <package> --package \
                 [--force]\nExample: /install daytona\n\n{}",
                format_known_extras()
            )));
            return Vec::new();
        }
        if names.len() > 1 {
            let label = if package { "package" } else { "extra" };
            self.mount(Entry::App(format!(
                "Only one {label} may be installed per /install command. Got: {}",
                names.join(", ")
            )));
            return Vec::new();
        }
        self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
        if package {
            if !is_valid_extra_name(names[0]) {
                self.mount(Entry::App(
                    "Invalid package name. Package names must be alphanumeric with `-`, `_`, or \
                     `.` (PEP 508)."
                        .into(),
                ));
                return Vec::new();
            }
            let package = names[0].to_owned();
            if force || args.contains(&"--yes") {
                return self.install_package(package);
            }
            // Python's `InstallPackageConfirmScreen`.
            self.modal = Some(super::Modal::InstallPackage(package));
            return Vec::new();
        }
        let extra = names[0].to_lowercase();
        if !is_valid_extra_name(&extra) {
            self.mount(Entry::App(
                "Invalid extra name. Extra names must be alphanumeric with `-`, `_`, or `.` (PEP \
                 508)."
                    .into(),
            ));
            return Vec::new();
        }
        // The compiled binary carries these as cargo features.
        if BUILT_IN_EXTRAS.contains(&extra.as_str()) {
            self.mount(Entry::App(format!(
                "Extra '{extra}' is already included in this build of dcode."
            )));
            return Vec::new();
        }
        if !known_extras().contains(&extra.as_str()) && !force {
            self.mount(Entry::App(format!(
                "'{extra}' is not a known extra.\nKnown extras: {}\n\nThis would run: \
                 `{}`\nRe-run with `--force` to install anyway: `/install {extra} --force`",
                known_extras().join(", "),
                install_extra_command(&extra)
            )));
            return Vec::new();
        }
        self.mount(Entry::App(format!("Installing extra '{extra}'...")));
        vec![Effect::Install { name: extra, package: false }]
    }

    /// Python's `_perform_package_install_unlocked`.
    fn install_package(&mut self, package: String) -> Vec<Effect> {
        self.mount(Entry::App(format!("Installing package '{package}'...")));
        vec![Effect::Install { name: package, package: true }]
    }

    /// Enter installs, Esc cancels (Python's `InstallPackageConfirmScreen`).
    pub(super) fn install_confirm_key(&mut self, key: crossterm::event::KeyEvent) -> Vec<Effect> {
        use crossterm::event::KeyCode;
        let Some(super::Modal::InstallPackage(package)) = &self.modal else { return Vec::new() };
        let package = package.clone();
        match key.code {
            KeyCode::Enter => {
                self.modal = None;
                self.install_package(package)
            }
            KeyCode::Esc => {
                self.modal = None;
                self.mount(Entry::App(format!("Cancelled install of package '{package}'.")));
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// The install attempt failed (this install method cannot add extras).
    pub(super) fn on_install_result(&mut self, output: String, log: String) -> Vec<Effect> {
        let detail = if output.is_empty() {
            String::new()
        } else {
            format!(": {}", last_chars(&output, 200))
        };
        self.mount(Entry::Error(format!("Install failed{detail}\nLog: {log}")));
        Vec::new()
    }

    /// `/uninstall`.
    pub(super) fn uninstall_command(&mut self, command: &str) -> Vec<Effect> {
        let parts: Vec<&str> = command.split_whitespace().collect();
        let args = parts.get(1..).unwrap_or_default();
        let names: Vec<&str> = args.iter().copied().filter(|p| !p.starts_with('-')).collect();
        let flags: Vec<&str> = args.iter().copied().filter(|p| p.starts_with('-')).collect();
        if names.is_empty() {
            // Python's `_format_removable_extras`: no uv receipt to read.
            self.mount(Entry::App(
                "Usage: /uninstall <extra>\nExample: /uninstall ollama\n\nCould not read the \
                 selected extras for this install."
                    .into(),
            ));
            return Vec::new();
        }
        if names.len() > 1 {
            self.mount(Entry::App(format!(
                "Only one extra may be removed per /uninstall command. Got: {}",
                names.join(", ")
            )));
            return Vec::new();
        }
        if !flags.is_empty() {
            self.mount(Entry::App(format!(
                "/uninstall takes no options. Unrecognized: {}",
                flags.join(", ")
            )));
            return Vec::new();
        }
        self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
        let extra = canonicalize_name(names[0]);
        if !is_valid_extra_name(&extra) {
            self.mount(Entry::App("Invalid extra name.".into()));
            return Vec::new();
        }
        self.mount(Entry::Error(UNINSTALL_METHOD_ERROR.into()));
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::canonicalize_name;

    #[test]
    fn canonical_names_follow_pep_503() {
        assert_eq!(canonicalize_name("Foo__Bar.baz"), "foo-bar-baz");
    }
}
