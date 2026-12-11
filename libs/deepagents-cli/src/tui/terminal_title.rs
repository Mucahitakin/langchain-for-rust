//! Terminal tab titles, Python's `deepagents_code.terminal_title`: control
//! characters stripped, pushed on start and popped on restore (XTWINOPS
//! 22/23).

use std::io::{IsTerminal, Write};

/// Python's `DEFAULT_TERMINAL_TAB_TITLE`.
pub const DEFAULT_TERMINAL_TAB_TITLE: &str = "{app_name} - {thread_name}";

const FIELDS: [&str; 4] = ["app_name", "branch", "cwd", "thread_name"];
const NO_TERMINAL_ESCAPE: &str = "DEEPAGENTS_CODE_NO_TERMINAL_ESCAPE";

/// One piece of a `str.format` template.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Piece {
    Text(String),
    Field(String),
}

/// Python's `string.Formatter().parse` restricted to plain fields: `None`
/// when a brace is unbalanced or a field carries a spec or conversion.
fn parse(template: &str) -> Option<Vec<Piece>> {
    let mut pieces = Vec::new();
    let mut text = String::new();
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                text.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                text.push('}');
            }
            '}' => return None,
            '{' => {
                let mut field = String::new();
                loop {
                    match chars.next()? {
                        '}' => break,
                        '{' => return None,
                        other => field.push(other),
                    }
                }
                if field.contains([':', '!']) {
                    return None;
                }
                if !text.is_empty() {
                    pieces.push(Piece::Text(std::mem::take(&mut text)));
                }
                pieces.push(Piece::Field(field));
            }
            other => text.push(other),
        }
    }
    if !text.is_empty() {
        pieces.push(Piece::Text(text));
    }
    Some(pieces)
}

/// Python's `_valid_template`.
pub fn valid_template(template: &str) -> bool {
    parse(template).is_some_and(|pieces| {
        pieces.iter().all(|p| match p {
            Piece::Field(name) => FIELDS.contains(&name.as_str()),
            Piece::Text(_) => true,
        })
    })
}

/// Python's `load_terminal_tab_title`: `[terminal].tab_title` of the config
/// document, or the default.
pub fn load_terminal_tab_title(document: &serde_json::Value) -> String {
    match document.get("terminal") {
        None => DEFAULT_TERMINAL_TAB_TITLE.into(),
        Some(serde_json::Value::Object(terminal)) => terminal
            .get("tab_title")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(DEFAULT_TERMINAL_TAB_TITLE)
            .to_owned(),
        Some(_) => {
            tracing::warn!("Ignoring malformed [terminal] in config.toml: expected a table");
            DEFAULT_TERMINAL_TAB_TITLE.into()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stream {
    Stderr,
    Stdout,
}

/// Python's `TerminalTitle`.
#[derive(Debug)]
pub struct TerminalTitle {
    template: String,
    app_name: String,
    stream: Option<Stream>,
    last_title: Option<String>,
    write_failed: bool,
}

impl TerminalTitle {
    /// The title of `template`, falling back to the default when invalid.
    pub fn new(template: &str, app_name: &str) -> Self {
        let template = if valid_template(template) {
            template.to_owned()
        } else {
            tracing::warn!(
                "Ignoring [terminal].tab_title={}: use only plain {{app_name}}, {{branch}}, \
                 {{cwd}}, {{thread_name}} fields; using {}",
                crate::paths::py_repr(template),
                crate::paths::py_repr(DEFAULT_TERMINAL_TAB_TITLE)
            );
            DEFAULT_TERMINAL_TAB_TITLE.to_owned()
        };
        Self {
            template,
            app_name: app_name.to_owned(),
            stream: None,
            last_title: None,
            write_failed: false,
        }
    }

    fn write(&mut self, sequence: &str) -> bool {
        let result = match self.stream {
            None => return false,
            Some(Stream::Stderr) => {
                let mut err = std::io::stderr();
                err.write_all(sequence.as_bytes()).and_then(|()| err.flush())
            }
            Some(Stream::Stdout) => {
                let mut out = std::io::stdout();
                out.write_all(sequence.as_bytes()).and_then(|()| out.flush())
            }
        };
        if let Err(error) = result {
            if self.write_failed {
                tracing::debug!("Could not update terminal title: {error}");
            } else {
                tracing::warn!("Could not update terminal title: {error}");
            }
            self.write_failed = true;
            return false;
        }
        true
    }

    /// Python's `start`: push the current title.
    pub fn start(&mut self, env: &crate::env::Env) {
        if self.stream.is_some() || crate::tui::truthy(env, NO_TERMINAL_ESCAPE) {
            return;
        }
        self.stream = if std::io::stderr().is_terminal() {
            Some(Stream::Stderr)
        } else if std::io::stdout().is_terminal() {
            Some(Stream::Stdout)
        } else {
            None
        };
        if self.stream.is_some() && !self.write("\x1b[22;0t") {
            self.stream = None;
        }
    }

    /// Python's `_render`.
    pub fn render(&self, thread_name: &str, cwd: &str, branch: &str) -> String {
        let template = if self.template == DEFAULT_TERMINAL_TAB_TITLE && thread_name.is_empty() {
            "{app_name}"
        } else {
            self.template.as_str()
        };
        let mut title = String::new();
        for piece in parse(template).unwrap_or_default() {
            match piece {
                Piece::Text(text) => title.push_str(&text),
                Piece::Field(name) => title.push_str(match name.as_str() {
                    "app_name" => &self.app_name,
                    "thread_name" => thread_name,
                    "cwd" => cwd,
                    _ => branch,
                }),
            }
        }
        let title: String =
            title.chars().filter(|c| crate::thread_names::is_printable(*c)).take(512).collect();
        if title.trim().is_empty() { self.app_name.clone() } else { title }
    }

    /// Python's `update`: write the title when it changed.
    pub fn update(&mut self, thread_name: &str, cwd: &str, branch: &str) {
        let title = self.render(thread_name, cwd, branch);
        if self.last_title.as_deref() != Some(title.as_str())
            && self.write(&format!("\x1b]0;{title}\x07"))
        {
            self.last_title = Some(title);
        }
    }

    /// Python's `invalidate`.
    pub fn invalidate(&mut self) {
        self.last_title = None;
    }

    /// Python's `restore`: pop the pushed title.
    pub fn restore(&mut self) {
        self.write("\x1b[23;0t");
        self.stream = None;
        self.last_title = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles_follow_python() {
        assert!(valid_template("{app_name} - {thread_name}"));
        assert!(valid_template("{{x}} {cwd}"));
        assert!(!valid_template("{app_name!r}"));
        assert!(!valid_template("{nope}"));
        assert!(!valid_template("{app_name"));
        let title = TerminalTitle::new(DEFAULT_TERMINAL_TAB_TITLE, "dcode");
        assert_eq!(title.render("", "/x", "main"), "dcode");
        assert_eq!(title.render("Fix\x07 login", "/x", "main"), "dcode - Fix login");
        let custom = TerminalTitle::new("{thread_name}", "dcode");
        assert_eq!(custom.render("", "/x", ""), "dcode");
    }
}
