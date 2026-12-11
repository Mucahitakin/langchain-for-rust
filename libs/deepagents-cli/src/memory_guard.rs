//! Protects machine-managed memory blocks from agent edits, Python's
//! `memory_guard.py` (`ManagedMemoryGuardMiddleware`) and the onboarding
//! name block helpers of `onboarding.py`.
//!
//! The onboarding flow writes the user's preferred name into the user
//! `AGENTS.md` between marker comments. The memory middleware strips HTML
//! comments before injecting memory, so the model cannot see the boundary;
//! this middleware restores the block after a `write_file`/`edit_file` that
//! changed it, and rejects a `delete` that would remove it.

use std::collections::HashMap;
use std::hash::Hash;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use langchain::agents::ToolOutput;
use langchain::agents::middleware::{Hooks, Middleware, NextTool, ToolRequest};
use serde_json::Value;

use crate::env::Env;

/// Python's `ONBOARDING_NAME_MEMORY_START`.
pub const ONBOARDING_NAME_MEMORY_START: &str = "<!-- deepagents:onboarding-name:start -->";
/// Python's `ONBOARDING_NAME_MEMORY_END`.
pub const ONBOARDING_NAME_MEMORY_END: &str = "<!-- deepagents:onboarding-name:end -->";

/// Python's `_GUARDED_TOOLS`.
const GUARDED_TOOLS: [&str; 3] = ["write_file", "edit_file", "delete"];

/// Python's `_REJECTION_MESSAGE`.
const REJECTION_MESSAGE: &str = "The region between the `deepagents:onboarding-name:start` and \
`deepagents:onboarding-name:end` markers in {path} is machine-managed and must not be edited. \
Your other changes to the file were kept, but the managed block was restored to its previous \
content. Do not modify content between those markers.";

/// Python's `_RESTORE_FAILED_MESSAGE`.
const RESTORE_FAILED_MESSAGE: &str = "The region between the \
`deepagents:onboarding-name:start` and `deepagents:onboarding-name:end` markers in {path} is \
machine-managed and must not be edited. Your edit changed it and the previous content could not \
be restored, so the managed block may now be corrupted. Do not modify content between those \
markers, and do not rely on this edit having succeeded.";

/// Python's `_DELETE_REJECTION_MESSAGE`.
const DELETE_REJECTION_MESSAGE: &str = "The guarded memory file {path} contains a \
machine-managed region between the `deepagents:onboarding-name:start` and \
`deepagents:onboarding-name:end` markers and must not be deleted. Do not delete this file or a \
parent directory that contains it.";

/// Python's `_upsert_onboarding_name_memory`: inserts or replaces the
/// managed block.
pub fn upsert_onboarding_name_memory(existing: &str, block: &str) -> String {
    let start = existing.find(ONBOARDING_NAME_MEMORY_START);
    let end = existing.find(ONBOARDING_NAME_MEMORY_END);
    if let (Some(start), Some(end)) = (start, end)
        && start < end
    {
        let end = end + ONBOARDING_NAME_MEMORY_END.len();
        let prefix = existing[..start].trim_end();
        let suffix = existing[end..].trim();
        let parts: Vec<&str> =
            [prefix, block, suffix].into_iter().filter(|p| !p.is_empty()).collect();
        return format!("{}\n", parts.join("\n\n").trim_end());
    }
    let base = existing.trim_end();
    if base.is_empty() {
        return format!("## User Preferences\n\n{block}\n");
    }
    if base.contains("## User Preferences") {
        return format!("{base}\n\n{block}\n");
    }
    format!("{base}\n\n## User Preferences\n\n{block}\n")
}

/// Python's `extract_onboarding_name_block`: the block with its markers.
pub fn extract_onboarding_name_block(text: &str) -> Option<&str> {
    let start = text.find(ONBOARDING_NAME_MEMORY_START)?;
    let end = text.find(ONBOARDING_NAME_MEMORY_END)?;
    if start >= end {
        return None;
    }
    Some(&text[start..end + ONBOARDING_NAME_MEMORY_END.len()])
}

/// Python's `strip_onboarding_name_markers`.
pub fn strip_onboarding_name_markers(text: &str) -> String {
    text.replace(ONBOARDING_NAME_MEMORY_START, "").replace(ONBOARDING_NAME_MEMORY_END, "")
}

/// Python's `str.splitlines(keepends=True)`.
fn splitlines_keepends(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let end = match c {
            '\r' => match chars.peek() {
                Some((j, '\n')) => {
                    let j = *j;
                    chars.next();
                    j + 1
                }
                _ => i + 1,
            },
            '\n' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}'
            | '\u{2029}' => i + c.len_utf8(),
            _ => continue,
        };
        lines.push(&text[start..end]);
        start = end;
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// An opcode `(tag, i1, i2, j1, j2)` of `SequenceMatcher.get_opcodes`.
type Opcode = (&'static str, usize, usize, usize, usize);

/// Python's `difflib.SequenceMatcher(None, a, b, autojunk=False)
/// .get_opcodes()`.
fn opcodes<T: Eq + Hash>(a: &[T], b: &[T]) -> Vec<Opcode> {
    let mut b2j: HashMap<&T, Vec<usize>> = HashMap::new();
    for (j, item) in b.iter().enumerate() {
        b2j.entry(item).or_default().push(j);
    }
    let longest = |alo: usize, ahi: usize, blo: usize, bhi: usize| {
        let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0);
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        for (i, item) in a.iter().enumerate().take(ahi).skip(alo) {
            let mut next: HashMap<usize, usize> = HashMap::new();
            for &j in b2j.get(item).map(Vec::as_slice).unwrap_or_default() {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let k = if j == 0 { 0 } else { j2len.get(&(j - 1)).copied().unwrap_or(0) } + 1;
                next.insert(j, k);
                if k > bestsize {
                    (besti, bestj, bestsize) = (i + 1 - k, j + 1 - k, k);
                }
            }
            j2len = next;
        }
        (besti, bestj, bestsize)
    };
    let mut queue = vec![(0, a.len(), 0, b.len())];
    let mut blocks = Vec::new();
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = longest(alo, ahi, blo, bhi);
        if k > 0 {
            blocks.push((i, j, k));
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    blocks.sort_unstable();
    let (mut i1, mut j1, mut k1) = (0, 0, 0);
    let mut merged = Vec::new();
    for (i2, j2, k2) in blocks {
        if i1 + k1 == i2 && j1 + k1 == j2 {
            k1 += k2;
        } else {
            if k1 > 0 {
                merged.push((i1, j1, k1));
            }
            (i1, j1, k1) = (i2, j2, k2);
        }
    }
    if k1 > 0 {
        merged.push((i1, j1, k1));
    }
    merged.push((a.len(), b.len(), 0));
    let (mut i, mut j) = (0, 0);
    let mut answer = Vec::new();
    for (ai, bj, size) in merged {
        let tag = match (i < ai, j < bj) {
            (true, true) => "replace",
            (true, false) => "delete",
            (false, true) => "insert",
            (false, false) => "",
        };
        if !tag.is_empty() {
            answer.push((tag, i, ai, j, bj));
        }
        (i, j) = (ai + size, bj + size);
        if size > 0 {
            answer.push(("equal", ai, i, bj, j));
        }
    }
    answer
}

/// Python's `_RestoreOutcome`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RestoreOutcome {
    Unchanged,
    Restored,
    Failed,
}

/// Python's `ManagedMemoryGuardMiddleware`: reverts agent edits to the
/// managed onboarding-name block of the guarded memory files.
pub struct ManagedMemoryGuard {
    guarded: Vec<PathBuf>,
    env: Env,
}

/// The key two paths compare by: Windows paths ignore case, as Python's
/// `WindowsPath` equality does.
fn path_key(path: &Path) -> String {
    let text = path.to_string_lossy();
    if cfg!(windows) { text.to_lowercase() } else { text.into_owned() }
}

impl ManagedMemoryGuard {
    /// A guard of `guarded_paths`, each resolved as Python's
    /// `Path(raw).expanduser().resolve()`.
    pub fn new(guarded_paths: &[PathBuf], env: Env) -> Self {
        let mut guarded: Vec<PathBuf> = Vec::new();
        for raw in guarded_paths {
            let resolved = resolve(&raw.to_string_lossy(), &env);
            if !guarded.iter().any(|g| path_key(g) == path_key(&resolved)) {
                guarded.push(resolved);
            }
        }
        if !guarded_paths.is_empty() && guarded.is_empty() {
            tracing::error!(
                "ManagedMemoryGuardMiddleware resolved no guarded paths from {guarded_paths:?}; \
                 managed memory-block protection is disabled"
            );
        }
        Self { guarded, env }
    }

    /// Python's `_guarded_path`.
    fn guarded_path(&self, name: &str, args: &Value) -> Option<PathBuf> {
        if !GUARDED_TOOLS.contains(&name) {
            return None;
        }
        let file_path = args.get("file_path").and_then(Value::as_str).filter(|p| !p.is_empty())?;
        let resolved = resolve(file_path, &self.env);
        if name == "delete" {
            // The guarded file is the target or lies under a deleted directory.
            let target = path_key(&resolved);
            return self
                .guarded
                .iter()
                .find(|guarded| {
                    let key = path_key(guarded);
                    Path::new(&key).starts_with(Path::new(&target))
                })
                .cloned();
        }
        let key = path_key(&resolved);
        self.guarded.iter().any(|g| path_key(g) == key).then_some(resolved)
    }

    /// Python's `_restore`.
    fn restore(path: &Path, before: &str, before_block: &str) -> RestoreOutcome {
        let Some(after) = read(path) else {
            tracing::warn!(
                "Guarded memory file {} is unreadable after edit; cannot restore managed block",
                path.display()
            );
            return RestoreOutcome::Failed;
        };
        let block_after = extract_onboarding_name_block(&after);
        if block_after == Some(before_block) {
            return RestoreOutcome::Unchanged;
        }
        let source = if block_after.is_some() {
            after.clone()
        } else {
            match without_managed_block_edits(before, &after, before_block) {
                Some(source) => strip_onboarding_name_markers(&source),
                None => {
                    tracing::error!(
                        "Could not locate previous managed block in {}; leaving the edited file \
                         untouched",
                        path.display()
                    );
                    return RestoreOutcome::Failed;
                }
            }
        };
        let restored = upsert_onboarding_name_memory(&source, before_block);
        if extract_onboarding_name_block(&restored) != Some(before_block) {
            tracing::error!(
                "Restored content for {} did not reproduce the managed block; leaving the edited \
                 file untouched",
                path.display()
            );
            return RestoreOutcome::Failed;
        }
        if let Err(error) = write(path, &restored) {
            tracing::warn!("Could not restore managed memory block at {}: {error}", path.display());
            return RestoreOutcome::Failed;
        }
        RestoreOutcome::Restored
    }
}

/// Python's `Path(raw).expanduser().resolve()`.
fn resolve(raw: &str, env: &Env) -> PathBuf {
    crate::hooks::config::resolve_path(&crate::mcp::trust::expanduser(raw, env))
}

/// Python's `_read`: UTF-8 text with universal newlines, without following
/// a final symlink; `None` when missing or unreadable.
fn read(path: &Path) -> Option<String> {
    let result = (|| -> std::io::Result<String> {
        let mut file = open_nofollow(path, false)?;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut file, &mut bytes)?;
        let text = String::from_utf8(bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(text.replace("\r\n", "\n").replace('\r', "\n"))
    })();
    match result {
        Ok(text) => Some(text),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            tracing::warn!("Could not read guarded memory file {}: {error}", path.display());
            None
        }
    }
}

/// Python's `_write`: truncates and writes without following a symlink.
fn write(path: &Path, content: &str) -> std::io::Result<()> {
    let mut file = open_nofollow(path, true)?;
    std::io::Write::write_all(&mut file, content.as_bytes())
}

fn open_nofollow(path: &Path, write: bool) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use rustix::fs::{Mode, OFlags};
        let flags = if write {
            OFlags::WRONLY | OFlags::TRUNC | OFlags::NOFOLLOW | OFlags::CLOEXEC
        } else {
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC
        };
        let fd = rustix::fs::open(path, flags, Mode::empty())?;
        Ok(std::fs::File::from(fd))
    }
    #[cfg(not(unix))]
    {
        // Windows has no `O_NOFOLLOW`; Python's `getattr(os, "O_NOFOLLOW", 0)`
        // opens normally there too.
        if write {
            std::fs::OpenOptions::new().write(true).truncate(true).open(path)
        } else {
            std::fs::File::open(path)
        }
    }
}

/// Python's `_line_range_for_block`.
fn line_range_for_block(before: &str, before_block: &str) -> Option<(usize, usize)> {
    let block_start = before.find(before_block)?;
    let block_end = block_start + before_block.len();
    let (mut start_line, mut end_line) = (None, None);
    let mut offset = 0;
    for (number, line) in splitlines_keepends(before).into_iter().enumerate() {
        let line_end = offset + line.len();
        if start_line.is_none() && offset <= block_start && block_start < line_end {
            start_line = Some(number);
        }
        if offset < block_end && block_end <= line_end {
            end_line = Some(number + 1);
            break;
        }
        offset = line_end;
    }
    Some((start_line?, end_line?))
}

/// Python's `_without_managed_block_edits`: `after` without the lines that
/// came from the managed block.
fn without_managed_block_edits(before: &str, after: &str, before_block: &str) -> Option<String> {
    let (block_start, block_end) = line_range_for_block(before, before_block)?;
    let before_lines = splitlines_keepends(before);
    let after_lines = splitlines_keepends(after);
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for (tag, before_start, before_end, after_start, after_end) in
        opcodes(&before_lines, &after_lines)
    {
        let overlaps = before_start < block_end && block_start < before_end;
        if tag == "insert" {
            if block_start < before_start && before_start < block_end {
                ranges.push((after_start, after_end));
            }
            continue;
        }
        if !overlaps || tag == "delete" {
            continue;
        }
        if tag == "equal" {
            let start = before_start.max(block_start);
            let end = before_end.min(block_end);
            ranges.push((after_start + start - before_start, after_start + end - before_start));
        } else {
            ranges.push((after_start, after_end));
        }
    }
    if ranges.is_empty() {
        return Some(after.to_owned());
    }
    ranges.sort_unstable();
    let mut parts = String::new();
    let mut cursor = 0;
    for (start, end) in ranges {
        let (mut range_start, mut range_end) = (start, end);
        if range_start < cursor {
            range_end = range_end.max(cursor);
            range_start = cursor;
        }
        for line in after_lines.get(cursor..range_start).unwrap_or_default() {
            parts.push_str(line);
        }
        cursor = range_end;
    }
    for line in after_lines.get(cursor..).unwrap_or_default() {
        parts.push_str(line);
    }
    Some(parts)
}

/// Python's `_reject_delete`.
fn reject_delete(path: &Path, before: Option<&str>) -> bool {
    match before {
        Some(before) => extract_onboarding_name_block(before).is_some(),
        None => path.exists(),
    }
}

fn message(template: &str, path: &Path) -> ToolOutput {
    ToolOutput::error(template.replace("{path}", &path.display().to_string()))
}

#[async_trait]
impl Middleware for ManagedMemoryGuard {
    fn name(&self) -> String {
        "ManagedMemoryGuardMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_tool_call(
        &self,
        request: ToolRequest,
        next: NextTool<'_>,
    ) -> langchain::Result<ToolOutput> {
        // Most calls are not guarded tools; they skip the blocking work.
        if !GUARDED_TOOLS.contains(&request.call.name.as_str()) {
            return next.run(request).await;
        }
        let Some(path) = self.guarded_path(&request.call.name, &request.call.args) else {
            return next.run(request).await;
        };
        let read_path = path.clone();
        let before = tokio::task::spawn_blocking(move || read(&read_path)).await.ok().flatten();
        if request.call.name == "delete" {
            let (check, held) = (path.clone(), before.clone());
            let reject =
                tokio::task::spawn_blocking(move || reject_delete(&check, held.as_deref()))
                    .await
                    .unwrap_or(true);
            if reject {
                return Ok(message(DELETE_REJECTION_MESSAGE, &path));
            }
            return next.run(request).await;
        }
        let Some(before) = before else { return next.run(request).await };
        let Some(before_block) = extract_onboarding_name_block(&before).map(str::to_owned) else {
            return next.run(request).await;
        };
        let result = next.run(request).await?;
        let restore_path = path.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            ManagedMemoryGuard::restore(&restore_path, &before, &before_block)
        })
        .await
        .unwrap_or(RestoreOutcome::Failed);
        Ok(match outcome {
            RestoreOutcome::Unchanged => result,
            RestoreOutcome::Restored => message(REJECTION_MESSAGE, &path),
            RestoreOutcome::Failed => message(RESTORE_FAILED_MESSAGE, &path),
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn opcodes_match_difflib() {
        let a = ["a", "b", "c", "d"];
        let b = ["a", "x", "c", "d", "e"];
        assert_eq!(
            opcodes(&a, &b),
            vec![
                ("equal", 0, 1, 0, 1),
                ("replace", 1, 2, 1, 2),
                ("equal", 2, 4, 2, 4),
                ("insert", 4, 4, 4, 5)
            ]
        );
    }

    #[test]
    fn edits_outside_the_block_survive_a_block_removal() {
        let block = format!("{ONBOARDING_NAME_MEMORY_START}\n- name\n{ONBOARDING_NAME_MEMORY_END}");
        let before = format!("# Notes\n\n## User Preferences\n\n{block}\n");
        let after = "# Notes\nmore\n\n## User Preferences\n\n- name\n".to_owned();
        let source = without_managed_block_edits(&before, &after, &block).unwrap();
        assert_eq!(source, "# Notes\nmore\n\n## User Preferences\n\n");
        assert_eq!(
            upsert_onboarding_name_memory(&source, &block),
            format!("# Notes\nmore\n\n## User Preferences\n\n{block}\n")
        );
    }
}
