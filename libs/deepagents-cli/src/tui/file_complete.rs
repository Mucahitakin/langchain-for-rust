//! `@` file completion: Python's `FuzzyFileController` and its helpers
//! (`_get_project_files`, `_scope_files_to_cwd`, `_score_entry`,
//! `_search_entries`) of `tui/widgets/autocomplete.py`.

use std::path::Path;
use std::process::Command;

use crate::tui::diff::SequenceMatcher;
use crate::tui::mentions::is_safe_file_path;

/// Python's `MAX_SUGGESTIONS`.
pub const MAX_SUGGESTIONS: usize = 10;
/// Python's `_MAX_FALLBACK_FILES`.
const MAX_FALLBACK_FILES: usize = 1000;
/// Python's `_MIN_FUZZY_SCORE`.
const MIN_FUZZY_SCORE: f64 = 15.0;
/// Python's `_FUZZY_FILENAME_WEIGHT`.
const FUZZY_FILENAME_WEIGHT: f64 = 30.0;

/// Python's `_FileEntry`.
#[derive(Debug, Clone)]
pub struct FileEntry {
    path: String,
    lower: String,
    filename: String,
    filename_start: usize,
    is_dotpath: bool,
}

/// Python's `_index_file`.
fn index_file(path: &str) -> FileEntry {
    let normalized = path.replace('\\', "/");
    let lower = normalized.to_lowercase();
    FileEntry {
        path: path.to_owned(),
        filename: normalized.rsplit('/').next().unwrap_or_default().to_lowercase(),
        filename_start: lower.rfind('/').map_or(0, |i| i + 1),
        lower,
        is_dotpath: path.split('/').any(|part| part.starts_with('.')),
    }
}

/// Python's `_index_files`.
pub fn index_files(paths: &[String]) -> Vec<FileEntry> {
    paths.iter().map(|p| index_file(p)).collect()
}

/// `len()` of a Python string.
fn py_len(text: &str) -> f64 {
    // Lengths of paths are small.
    #[allow(clippy::cast_precision_loss)]
    let len = text.chars().count() as f64;
    len
}

/// Python's `_substring_score`.
fn substring_score(query: &str, entry: &FileEntry) -> Option<f64> {
    let bonus = 1.0 / py_len(&entry.path);
    if let Some(idx) = entry.filename.find(query) {
        if idx == 0 {
            return Some(150.0 + bonus);
        }
        if entry.filename[..idx].ends_with(['_', '-', '.']) {
            return Some(120.0 + bonus);
        }
        return Some(100.0 + bonus);
    }
    let idx = entry.lower.find(query)?;
    if idx == entry.filename_start {
        return Some(80.0 + bonus);
    }
    if idx == 0 || entry.lower[..idx].ends_with(['/', '_', '-', '.']) {
        return Some(60.0 + bonus);
    }
    Some(40.0 + bonus)
}

/// Python's `_score_entry`.
fn score_entry(query: &str, entry: &FileEntry) -> f64 {
    if let Some(score) = substring_score(query, entry) {
        return score;
    }
    let a: Vec<char> = query.chars().collect();
    let b: Vec<char> = entry.filename.chars().collect();
    let total = a.len() + b.len();
    if total == 0 {
        return 0.0;
    }
    // Lengths of paths are small.
    #[allow(clippy::cast_precision_loss)]
    let bound = 2.0 * a.len().min(b.len()) as f64 / total as f64;
    if bound * FUZZY_FILENAME_WEIGHT < MIN_FUZZY_SCORE {
        return 0.0;
    }
    let score = SequenceMatcher::new(&a, &b).ratio() * FUZZY_FILENAME_WEIGHT;
    if score >= MIN_FUZZY_SCORE { score } else { 0.0 }
}

/// Python's `_search_entries`.
pub fn search_entries(
    query: &str,
    entries: &[FileEntry],
    limit: usize,
    include_dotfiles: bool,
) -> Vec<String> {
    let entries: Vec<&FileEntry> =
        entries.iter().filter(|e| include_dotfiles || !e.is_dotpath).collect();
    if query.is_empty() {
        let mut paths: Vec<&str> = entries.iter().map(|e| e.path.as_str()).collect();
        paths.sort_by_key(|p| (p.matches('/').count(), p.to_lowercase()));
        return paths.into_iter().take(limit).map(str::to_owned).collect();
    }
    let query = query.to_lowercase();
    let mut scored: Vec<(f64, &str)> = entries
        .iter()
        .map(|e| (score_entry(&query, e), e.path.as_str()))
        .filter(|(score, _)| *score >= MIN_FUZZY_SCORE)
        .collect();
    // Python's stable `sort(key=-score)`.
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.into_iter().take(limit).map(|(_, p)| p.to_owned()).collect()
}

/// Python's `_run_git_ls_files`.
fn git_ls_files(root: &Path, extra: &[&str]) -> Option<Vec<String>> {
    let output = Command::new("git")
        .arg("ls-files")
        .arg("-z")
        .args(extra)
        .current_dir(root)
        .env("LC_ALL", "C")
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    Some(text.split('\0').filter(|f| !f.is_empty()).map(str::to_owned).collect())
}

/// Python's `_get_project_files`.
pub fn project_files(root: &Path) -> Vec<String> {
    if let Some(tracked) = git_ls_files(root, &[]) {
        let untracked = git_ls_files(root, &["--others", "--exclude-standard"]).unwrap_or_default();
        let mut seen = std::collections::HashSet::new();
        return tracked.into_iter().chain(untracked).filter(|f| seen.insert(f.clone())).collect();
    }
    // Python's glob fallback: four levels, no hidden parts.
    let mut files = Vec::new();
    let mut level = vec![root.to_path_buf()];
    for _ in 0..4 {
        let mut next = Vec::new();
        let mut entries: Vec<std::path::PathBuf> = level
            .iter()
            .filter_map(|dir| std::fs::read_dir(dir).ok())
            .flat_map(|it| it.filter_map(Result::ok).map(|e| e.path()))
            .collect();
        entries.sort();
        for path in entries {
            let Ok(relative) = path.strip_prefix(root) else { continue };
            let relative = relative.to_string_lossy().replace('\\', "/");
            if path.is_dir() {
                next.push(path);
            } else if path.is_file() && !relative.split('/').any(|p| p.starts_with('.')) {
                files.push(relative);
            }
            if files.len() >= MAX_FALLBACK_FILES {
                return files;
            }
        }
        level = next;
    }
    files
}

/// Python's `_scope_files_to_cwd`.
pub fn scope_files_to_cwd(files: Vec<String>, project_root: &Path, cwd: &Path) -> Vec<String> {
    let files: Vec<String> = files.into_iter().filter(|p| is_safe_file_path(p)).collect();
    if cwd == project_root {
        return files;
    }
    let Ok(relative) = cwd.strip_prefix(project_root) else { return Vec::new() };
    let prefix = format!("{}/", relative.to_string_lossy().replace('\\', "/"));
    files.into_iter().filter_map(|p| p.strip_prefix(&prefix).map(str::to_owned)).collect()
}

/// Python's `_load_file_index` for a working directory.
pub fn load_file_index(cwd: &Path) -> Vec<FileEntry> {
    let root = crate::paths::find_project_root(cwd).unwrap_or_else(|| cwd.to_path_buf());
    index_files(&scope_files_to_cwd(project_files(&root), &root, cwd))
}

/// Python's `FuzzyFileController.can_handle`, with the `@` index.
pub fn mention_start(text: &str, cursor: usize) -> Option<usize> {
    let chars: Vec<char> = text.chars().collect();
    if cursor == 0 || cursor > chars.len() {
        return None;
    }
    let before = &chars[..cursor];
    let at = before.iter().rposition(|c| *c == '@')?;
    if at > 0 && before[at - 1] == '@' {
        return None;
    }
    (!before[at..].contains(&' ')).then_some(at)
}

/// Python's `_get_fuzzy_suggestions`: `(label, type hint)` rows.
pub fn suggestions(search: &str, entries: &[FileEntry]) -> Vec<(String, String)> {
    search_entries(search, entries, MAX_SUGGESTIONS, search.starts_with('.'))
        .into_iter()
        .map(|path| {
            let ext = Path::new(&path)
                .extension()
                .map(|e| e.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            let hint = if ext.is_empty() { "file".to_owned() } else { ext };
            (format!("@{path}"), hint)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_like_python() {
        let files: Vec<String> =
            ["src/main.rs", "src/app_main.rs", "docs/readme.md", ".github/ci.yml", "lib/domain.rs"]
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
        let entries = index_files(&files);
        assert_eq!(search_entries("main", &entries, 10, false)[0], "src/main.rs");
        assert!(!search_entries("ci", &entries, 10, false).contains(&".github/ci.yml".to_owned()));
        assert_eq!(search_entries("", &entries, 2, false), vec!["docs/readme.md", "lib/domain.rs"]);
        assert_eq!(mention_start("see @sr", 7), Some(4));
        assert_eq!(mention_start("see @sr x", 9), None);
        assert_eq!(mention_start("@@x", 3), None);
    }
}
