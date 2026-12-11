//! File helpers of the transcript and the approval prompt, Python's
//! `file_ops.py`: sensitive-file detection, dotenv redaction, physical
//! paths of tool paths, and the before/after previews of file tools.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::tui::diff::{DiffStats, compute_unified_diff};
use crate::tui::text::py_str;

const SENSITIVE_FILE_NAMES: [&str; 17] = [
    ".envrc",
    ".netrc",
    "_netrc",
    ".pgpass",
    ".npmrc",
    ".pypirc",
    ".htpasswd",
    ".git-credentials",
    "credentials",
    "credentials.json",
    "token.json",
    "auth.json",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    ".env",
];
const SENSITIVE_FILE_SUFFIXES: [&str; 6] = [".pem", ".key", ".pfx", ".p12", ".keystore", ".jks"];
const DOTENV_MASK: &str = "••••••";
const DOTENV_SHOWN_FLAGS: [&str; 8] = ["true", "false", "yes", "no", "on", "off", "0", "1"];

/// Python's `_CREDENTIAL_NOTICE`.
pub const CREDENTIAL_NOTICE: &str = "Contents hidden — file may contain credentials";
/// Python's `_DOTENV_NOTICE`.
pub const DOTENV_NOTICE: &str = "Values hidden — keys, flags, and URL hosts shown";

fn file_name_lower(path: &str) -> String {
    let trimmed = path.trim_end_matches(['/', '\\']);
    trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed).to_lowercase()
}

/// Python's `is_dotenv_file_path`.
pub fn is_dotenv_file_path(path: &str) -> bool {
    let name = file_name_lower(path);
    name == ".env" || name.starts_with(".env.")
}

/// Python's `is_sensitive_file_path`.
pub fn is_sensitive_file_path(path: &str) -> bool {
    let name = file_name_lower(path);
    if name.is_empty() {
        return false;
    }
    is_dotenv_file_path(path)
        || SENSITIVE_FILE_NAMES.contains(&name.as_str())
        || SENSITIVE_FILE_SUFFIXES.iter().any(|s| name.ends_with(s))
}

fn dotenv_url_destination(value: &str) -> Option<String> {
    if value.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return None;
    }
    let (scheme, rest) = value.split_once("://")?;
    if !["http", "https", "ws", "wss"].contains(&scheme.to_lowercase().as_str()) {
        return None;
    }
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    if host_port.is_empty() {
        return None;
    }
    let mut shown = format!("{scheme}://{}", host_port.to_lowercase());
    let tail = &rest[end..];
    if !tail.trim_matches('/').is_empty() {
        shown.push_str("/…");
    }
    Some(shown)
}

fn redact_dotenv_value(raw: &str) -> String {
    let value = raw.trim();
    if value.is_empty() {
        return raw.to_owned();
    }
    let chars: Vec<char> = value.chars().collect();
    let value = if chars.len() >= 2
        && (chars[0] == '\'' || chars[0] == '"')
        && chars[chars.len() - 1] == chars[0]
    {
        chars[1..chars.len() - 1].iter().collect::<String>()
    } else {
        value.split(" #").next().unwrap_or(value).trim().to_owned()
    };
    if DOTENV_SHOWN_FLAGS.contains(&value.to_lowercase().as_str()) {
        return value;
    }
    dotenv_url_destination(&value).unwrap_or_else(|| DOTENV_MASK.to_owned())
}

/// Python's `redact_dotenv_line`.
pub fn redact_dotenv_line(line: &str) -> String {
    let stripped = line.trim();
    if stripped.is_empty() {
        return line.to_owned();
    }
    if stripped.starts_with('#') {
        let lead = &line[..line.len() - line.trim_start().len()];
        return format!("{lead}# {DOTENV_MASK}");
    }
    let lead_len = line.len() - line.trim_start().len();
    let mut rest = &line[lead_len..];
    let mut lead = line[..lead_len].to_owned();
    if let Some(after) = rest.strip_prefix("export")
        && after.starts_with(char::is_whitespace)
    {
        let ws = after.len() - after.trim_start().len();
        lead.push_str(&rest[..6 + ws]);
        rest = &after[ws..];
    }
    let key_end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
        .unwrap_or(rest.len());
    let key = &rest[..key_end];
    if key.is_empty() || key.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
        return DOTENV_MASK.to_owned();
    }
    let after_key = &rest[key_end..];
    let ws1 = after_key.len() - after_key.trim_start().len();
    let Some(after_eq) = after_key[ws1..].strip_prefix('=') else { return DOTENV_MASK.to_owned() };
    let ws2 = after_eq.len() - after_eq.trim_start().len();
    let eq = &after_key[..ws1 + 1 + ws2];
    format!("{lead}{key}{eq}{}", redact_dotenv_value(&after_eq[ws2..]))
}

/// Python's `redact_dotenv_content`.
pub fn redact_dotenv_content(content: &str) -> String {
    content.split('\n').map(redact_dotenv_line).collect::<Vec<_>>().join("\n")
}

/// Python's `format_display_path`.
pub fn format_display_path(path: &str) -> String {
    if path.is_empty() {
        return "(unknown)".into();
    }
    if path.starts_with('/') || path.starts_with('\\') || Path::new(path).is_absolute() {
        let name = file_name_lower_preserving(path);
        return if name.is_empty() { path.to_owned() } else { name };
    }
    path.to_owned()
}

fn file_name_lower_preserving(path: &str) -> String {
    let trimmed = path.trim_end_matches(['/', '\\']);
    trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed).to_owned()
}

/// Python's `resolve_physical_path`: the host path of a tool path. The
/// tools see the working directory's drive as `/` and other drives below
/// `/mnt/<letter>` (see [`crate::paths::host_tool_path`]).
pub fn resolve_physical_path(path: &str, cwd: &Path, agent_dir: Option<&Path>) -> Option<PathBuf> {
    if path.is_empty() {
        return None;
    }
    if let (Some(dir), Some(rest)) = (agent_dir, path.strip_prefix("/memories/")) {
        return Some(dir.join(rest.trim_start_matches('/')));
    }
    let p = Path::new(path);
    if p.is_absolute() {
        return Some(p.to_path_buf());
    }
    if cfg!(windows) && path.starts_with('/') {
        let mount = format!("{}/", crate::paths::DRIVE_MOUNT);
        if let Some(rest) = path.strip_prefix(&mount) {
            let (letter, tail) = rest.split_once('/').unwrap_or((rest, ""));
            if letter.len() == 1 && letter.chars().all(|c| c.is_ascii_alphabetic()) {
                return Some(PathBuf::from(format!(
                    "{}:\\{}",
                    letter.to_uppercase(),
                    tail.replace('/', "\\")
                )));
            }
        }
        let root = cwd.ancestors().last().unwrap_or(cwd);
        return Some(root.join(path.trim_start_matches('/')));
    }
    Some(cwd.join(p))
}

fn safe_read(path: &Path) -> Option<String> {
    std::fs::read(path).ok().map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
}

/// The tool path argument, `file_path` or `path`.
pub fn tool_path(args: &Map<String, Value>) -> String {
    args.get("file_path")
        .filter(|v| crate::tui::text::py_truthy(v))
        .or_else(|| args.get("path").filter(|v| crate::tui::text::py_truthy(v)))
        .map(py_str)
        .unwrap_or_default()
}

/// What the approval prompt shows for a file tool, Python's renderers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalBody {
    /// `key: value` lines, Python's `GenericApprovalWidget`.
    Generic(Vec<(String, String)>),
    /// Python's `WriteFileApprovalWidget`.
    Write {
        /// Displayed path.
        file_path: String,
        /// The new content.
        content: String,
        /// Extension for the fence.
        extension: String,
    },
    /// Python's `EditFileApprovalWidget`.
    Edit {
        /// Displayed path.
        file_path: String,
        /// Unified diff lines.
        diff_lines: Vec<String>,
        /// The old fragment (or file).
        old_string: String,
        /// The new fragment (or file).
        new_string: String,
        /// Counts before truncation, if known.
        stats: Option<DiffStats>,
        /// Show the line-number gutter.
        show_numbers: bool,
    },
}

fn generic(args: &Map<String, Value>) -> ApprovalBody {
    ApprovalBody::Generic(
        args.iter().filter(|(_, v)| !v.is_null()).map(|(k, v)| (k.clone(), py_str(v))).collect(),
    )
}

fn display_content(value: Option<&Value>) -> String {
    match value {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => serde_json::to_string_pretty(other).unwrap_or_else(|_| py_str(other)),
    }
}

/// Python's `get_renderer(tool).get_approval_widget(args)`.
pub fn approval_body(
    tool: &str,
    args: &Map<String, Value>,
    cwd: &Path,
    agent_dir: Option<&Path>,
) -> ApprovalBody {
    match tool {
        "task" => ApprovalBody::Generic(Vec::new()),
        "write_file" => {
            let file_path = args.get("file_path").map(py_str).unwrap_or_default();
            let extension =
                file_path.rsplit_once('.').map_or_else(|| "text".to_owned(), |(_, e)| e.to_owned());
            ApprovalBody::Write {
                file_path,
                content: display_content(args.get("content")),
                extension,
            }
        }
        "delete" => {
            let path = tool_path(args);
            let display = format_display_path(&path);
            let physical = resolve_physical_path(&path, cwd, agent_dir);
            let mut details = vec!["Action: Delete file or directory".to_owned()];
            let mut error = None;
            match &physical {
                None => error = Some("Unable to resolve file path.".to_owned()),
                Some(p) => match safe_read(p) {
                    Some(before) => {
                        let (diff, stats) = compute_unified_diff(&before, "", &display, Some(100));
                        if let Some(diff) = diff {
                            return ApprovalBody::Edit {
                                file_path: display,
                                diff_lines: diff,
                                old_string: String::new(),
                                new_string: String::new(),
                                stats: Some(stats),
                                show_numbers: false,
                            };
                        }
                        details.push(format!("Lines to delete: {}", count_lines(&before)));
                    }
                    None if p.exists() => details.push("Contents: directory or unreadable file".into()),
                    None => details
                        .push("Contents: could not be read — this prompt cannot show what will be deleted".into()),
                },
            }
            let mut rows = vec![("file_path".to_owned(), display)];
            rows.push(("details".to_owned(), details.join("\n")));
            if let Some(error) = error {
                rows.push(("error".to_owned(), error));
            }
            ApprovalBody::Generic(rows)
        }
        "edit_file" => edit_body(args, cwd, agent_dir),
        _ => generic(args),
    }
}

fn edit_body(args: &Map<String, Value>, cwd: &Path, agent_dir: Option<&Path>) -> ApprovalBody {
    let file_path = args.get("file_path").map(py_str).unwrap_or_default();
    let display = format_display_path(&file_path);
    if let (Some(Value::String(old)), Some(Value::String(new))) =
        (args.get("old_string"), args.get("new_string"))
        && let Some(physical) = resolve_physical_path(&file_path, cwd, agent_dir)
        && let Some(before) = safe_read(&physical)
        && (before.matches('\n').count() <= 100_000 || is_sensitive_file_path(&file_path))
    {
        let replace_all = args.get("replace_all").is_some_and(crate::tui::text::py_truthy);
        match deepagents::backends::utils::perform_string_replacement(
            &before,
            old,
            new,
            replace_all,
        ) {
            Ok((after, _)) => {
                let (diff, stats) = compute_unified_diff(&before, &after, &display, None);
                if let Some(diff) = diff {
                    return ApprovalBody::Edit {
                        file_path: display,
                        diff_lines: diff,
                        old_string: before,
                        new_string: after,
                        stats: Some(stats),
                        show_numbers: true,
                    };
                }
            }
            Err(error) => {
                return ApprovalBody::Generic(vec![
                    ("file_path".into(), display),
                    ("error".into(), error),
                ]);
            }
        }
    }
    let old_string = display_content(args.get("old_string"));
    let new_string = display_content(args.get("new_string"));
    ApprovalBody::Edit {
        file_path: display,
        diff_lines: crate::tui::diff::fragment_diff(&old_string, &new_string),
        old_string,
        new_string,
        stats: None,
        show_numbers: false,
    }
}

/// Python's `_count_lines`.
pub fn count_lines(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.matches('\n').count() + usize::from(!text.ends_with('\n'))
    }
}

/// Tracks the content of files before a write, edit or delete so the
/// transcript can show the change, Python's `FileOpTracker`.
#[derive(Debug, Clone)]
pub struct FileOp {
    /// `write_file`, `edit_file` or `delete`.
    pub tool: String,
    /// Displayed path.
    pub display_path: String,
    /// The host path.
    pub physical: Option<PathBuf>,
    /// Content before the call; `None` when it could not be read.
    pub before: Option<String>,
}

/// A finished file operation's diff, Python's `FileOperationRecord`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileDiff {
    /// The tool.
    pub tool: String,
    /// Displayed path.
    pub display_path: String,
    /// Unified diff lines (`None` without changes).
    pub diff: Option<Vec<String>>,
    /// Counts.
    pub stats: DiffStats,
    /// The line-number gutter, captured when the diff is mounted (Python's
    /// `show_numbers=adapter._show_diff_line_numbers`).
    pub show_numbers: bool,
}

impl FileOp {
    /// Python's `start_operation`.
    pub fn start(
        tool: &str,
        args: &Map<String, Value>,
        cwd: &Path,
        agent_dir: Option<&Path>,
    ) -> Option<Self> {
        if !["write_file", "edit_file", "delete"].contains(&tool) {
            return None;
        }
        let path = tool_path(args);
        let physical = resolve_physical_path(&path, cwd, agent_dir);
        let before = match &physical {
            Some(p) if p.exists() => safe_read(p),
            _ => Some(String::new()),
        };
        Some(Self {
            tool: tool.to_owned(),
            display_path: format_display_path(&path),
            physical,
            before,
        })
    }

    /// Python's `complete_with_message` for a successful call.
    pub fn finish(&self) -> Option<FileDiff> {
        let after =
            if self.tool == "delete" { String::new() } else { safe_read(self.physical.as_ref()?)? };
        let before = self.before.clone().unwrap_or_default();
        let (diff, stats) = compute_unified_diff(&before, &after, &self.display_path, Some(100));
        Some(FileDiff {
            tool: self.tool.clone(),
            display_path: self.display_path.clone(),
            diff,
            stats,
            show_numbers: true,
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn sensitive_paths() {
        assert!(is_sensitive_file_path("/a/.env.local"));
        assert!(is_sensitive_file_path("C:\\keys\\server.PEM"));
        assert!(!is_sensitive_file_path("src/main.rs"));
    }

    #[test]
    fn dotenv_redaction() {
        assert_eq!(redact_dotenv_line("API_KEY=abc123"), "API_KEY=••••••");
        assert_eq!(redact_dotenv_line("export DEBUG = true"), "export DEBUG = true");
        assert_eq!(
            redact_dotenv_line("URL=https://user:pw@example.com/x"),
            "URL=https://example.com/…"
        );
        assert_eq!(redact_dotenv_line("  # secret"), "  # ••••••");
    }

    #[test]
    fn display_paths() {
        assert_eq!(format_display_path("/a/b/c.txt"), "c.txt");
        assert_eq!(format_display_path("rel/c.txt"), "rel/c.txt");
        assert_eq!(format_display_path(""), "(unknown)");
    }
}
