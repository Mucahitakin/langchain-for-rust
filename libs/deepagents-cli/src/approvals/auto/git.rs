//! The `origin` remote of the worktree, Python's
//! `_git.read_git_remote_url_from_filesystem` with `find_git_root`,
//! `_find_git_config_dir`, `_submodule_git_dir` and `_read_git_config_value`.

use std::path::{Path, PathBuf};

use crate::mcp::trust::{
    find_git_common_dir, is_valid_git_common_dir, parse_trusted_git_dir_pointer, resolve,
};

/// Python's `_parse_git_dir_pointer`: a `.git` file's `gitdir:` target.
fn parse_git_dir_pointer(git_entry: &Path) -> Option<PathBuf> {
    let raw = std::fs::read_to_string(git_entry).ok()?;
    let pointer = raw.trim().strip_prefix("gitdir: ")?.trim();
    if pointer.is_empty() {
        return None;
    }
    let mut git_dir = PathBuf::from(pointer);
    if !git_dir.is_absolute() {
        git_dir = git_entry.parent()?.join(git_dir);
    }
    Some(resolve(&git_dir))
}

/// Python's `find_git_root`.
pub fn find_git_root(path: &Path) -> Option<PathBuf> {
    let mut current = resolve(path);
    if !current.is_dir() {
        current = current.parent()?.to_path_buf();
    }
    for directory in current.ancestors() {
        let git_entry = directory.join(".git");
        if git_entry.is_dir() {
            return Some(directory.to_path_buf());
        }
        if git_entry.is_file() {
            return parse_git_dir_pointer(&git_entry)
                .filter(|dir| dir.is_dir())
                .map(|_| directory.to_path_buf());
        }
    }
    None
}

/// Python's `_read_git_config_value`.
pub fn read_git_config_value(raw: &str, section: &str, key: &str) -> Option<String> {
    let mut in_section = false;
    let expected = section.replace(' ', "").to_lowercase();
    for line in raw.lines() {
        let stripped = line.trim();
        if stripped.starts_with('[') && stripped.ends_with(']') {
            in_section = stripped.replace(' ', "").to_lowercase() == expected;
            continue;
        }
        if let Some((name, value)) = stripped.split_once('=')
            && in_section
            && name.trim().to_lowercase() == key
        {
            let value = value.trim();
            return (!value.is_empty()).then(|| value.to_owned());
        }
    }
    None
}

/// Python's `_submodule_git_dir`.
fn submodule_git_dir(root: &Path, parent_config_dir: &Path) -> Option<PathBuf> {
    let git_entry = root.join(".git");
    if git_entry.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink())
        || !git_entry.is_file()
    {
        return None;
    }
    let git_dir = parse_trusted_git_dir_pointer(&git_entry)?;
    if !is_valid_git_common_dir(&git_dir) || !git_dir.starts_with(parent_config_dir.join("modules"))
    {
        return None;
    }
    let raw = std::fs::read_to_string(git_dir.join("config")).ok()?;
    let worktree = read_git_config_value(&raw, "[core]", "worktree")?;
    let mut candidate = PathBuf::from(worktree);
    if !candidate.is_absolute() {
        candidate = git_dir.join(candidate);
    }
    (dunce::canonicalize(candidate).ok()? == root).then_some(git_dir)
}

/// Python's `_find_git_config_dir`.
fn find_git_config_dir(path: &Path) -> Option<PathBuf> {
    let root = find_git_root(path)?;
    if let Some(common) = find_git_common_dir(&root) {
        return Some(common);
    }
    let parent = find_git_config_dir(root.parent()?)?;
    submodule_git_dir(&root, &parent)
}

/// Python's `read_git_remote_url_from_filesystem`: the `origin` URL, `""`
/// outside a repository, `None` when no `origin` URL is configured.
pub fn read_git_remote_url_from_filesystem(path: &Path) -> Option<String> {
    let Some(config_dir) = find_git_config_dir(path) else { return Some(String::new()) };
    let raw = std::fs::read_to_string(config_dir.join("config")).ok()?;
    read_git_config_value(&raw, "[remote \"origin\"]", "url")
}
