//! `@file` mentions of a prompt: Python's `parse_file_mentions`
//! (`input.py`) and the `## Referenced Files` context the Textual adapter
//! appends (`execute_task_textual` with `_read_mentioned_file`).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use regex::Regex;
use unicode_general_category::{GeneralCategory, get_general_category};

/// Python's `max_embed_bytes`.
pub const MAX_EMBED_BYTES: u64 = 256 * 1024;

/// Python's `FILE_MENTION_PATTERN`.
fn mention_pattern() -> Option<&'static Regex> {
    static PATTERN: OnceLock<Option<Regex>> = OnceLock::new();
    PATTERN
        .get_or_init(|| Regex::new(r"@(?P<path>(?:\\.|(?:[\w.~/\\:-]|[^\x00-\x7f\s]))+)").ok())
        .as_ref()
}

/// Python's `is_safe_file_path`: no hidden Unicode and no control or
/// format characters besides the space.
pub fn is_safe_file_path(path: &str) -> bool {
    if !crate::tui::text::detect_dangerous_unicode(path).is_empty() {
        return false;
    }
    path.chars().all(|c| {
        c == ' '
            || !matches!(
                get_general_category(c),
                GeneralCategory::Control
                    | GeneralCategory::Format
                    | GeneralCategory::Surrogate
                    | GeneralCategory::PrivateUse
                    | GeneralCategory::Unassigned
            )
    }) && !path.contains(['\u{2028}', '\u{2029}'])
}

/// Python's `_resolve_file_mention`: the full path, then prefixes before
/// non-ASCII characters.
fn resolve_mention(path: &Path) -> Option<PathBuf> {
    let text = path.to_string_lossy().into_owned();
    let mut ends = vec![text.len()];
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for &(index, c) in chars.iter().skip(1).rev() {
        if !c.is_ascii() {
            ends.push(index);
        }
    }
    ends.into_iter().find_map(|end| {
        let candidate = Path::new(&text[..end]);
        let resolved = std::fs::canonicalize(candidate).ok()?;
        resolved.is_file().then(|| strip_verbatim(resolved))
    })
}

/// `canonicalize` on Windows gives `\\?\C:\…`; Python's `resolve` does not.
fn strip_verbatim(path: PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    match text.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC\\") => PathBuf::from(rest),
        _ => path,
    }
}

/// Python's `parse_file_mentions`: the existing files mentioned by `text`,
/// relative ones against `cwd`, `~` against `home`.
pub fn parse_file_mentions(text: &str, cwd: &Path, home: Option<&Path>) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let Some(pattern) = mention_pattern() else { return files };
    for captures in pattern.captures_iter(text) {
        let (Some(whole), Some(raw)) = (captures.get(0), captures.name("path")) else { continue };
        // Python's `EMAIL_PREFIX_PATTERN` on the text before the `@`.
        if text[..whole.start()]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || "._%+-".contains(c))
        {
            continue;
        }
        let clean = raw.as_str().replace("\\ ", " ");
        if !is_safe_file_path(&clean) {
            continue;
        }
        let expanded = match (clean.strip_prefix('~'), home) {
            (Some(rest), Some(home)) if rest.is_empty() || rest.starts_with(['/', '\\']) => {
                home.join(rest.trim_start_matches(['/', '\\']))
            }
            _ => PathBuf::from(&clean),
        };
        let path = if expanded.is_absolute() { expanded } else { cwd.join(expanded) };
        if let Some(resolved) = resolve_mention(&path) {
            files.push(resolved);
        }
    }
    files
}

/// Python's `_read_mentioned_file`.
fn read_mentioned_file(path: &Path) -> Result<String, String> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let size = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size > MAX_EMBED_BYTES {
        return Ok(format!(
            "\n### {name}\nPath: `{}`\nSize: {}KB (too large to embed, use read_file tool to view)",
            path.display(),
            size / 1024
        ));
    }
    let content = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    Ok(format!("\n### {name}\nPath: `{}`\n```text\n{content}\n```", path.display()))
}

/// The prompt the agent gets: `text`, plus Python's `## Referenced Files`
/// section when it mentions files.
pub fn expand_file_mentions(text: &str, cwd: &Path, home: Option<&Path>) -> String {
    let files = parse_file_mentions(text, cwd, home);
    if files.is_empty() {
        return text.to_owned();
    }
    let mut parts = vec![text.to_owned(), "\n\n## Referenced Files\n".to_owned()];
    for file in files {
        parts.push(read_mentioned_file(&file).unwrap_or_else(|error| {
            let name =
                file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            format!("\n### {name}\n[Error reading file: {error}]")
        }));
    }
    parts.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mentions_embed_files_and_skip_emails() {
        let dir = std::env::temp_dir().join(format!("dcode-mention-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), "hello").unwrap();
        let text = expand_file_mentions("see @a.txt and me@a.txt", &dir, None);
        assert!(text.starts_with(
            "see @a.txt and me@a.txt\n\n\n## Referenced Files\n\n\n### a.txt\nPath: `"
        ));
        assert!(text.ends_with("a.txt`\n```text\nhello\n```"));
        assert_eq!(text.matches("### a.txt").count(), 1);
        assert_eq!(expand_file_mentions("no @missing.txt", &dir, None), "no @missing.txt");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
