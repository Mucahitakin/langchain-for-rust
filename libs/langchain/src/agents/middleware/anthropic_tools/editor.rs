//! The commands of the text editor and memory tools, over any storage. Results
//! and errors follow Anthropic's reference implementation.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::Deserialize;

use super::paths;

/// Files with more lines are not shown.
const MAX_LINES: usize = 999_999;
/// Lines shown around an edit.
const SNIPPET_CONTEXT: usize = 4;
/// Depth of directory listings.
const LIST_DEPTH: usize = 2;

/// The arguments of both tools; each command uses some of them.
#[derive(Debug, Default, Deserialize, JsonSchema)]
pub(super) struct EditorArgs {
    /// `view`, `create`, `str_replace`, `insert`, `delete` or `rename`.
    pub command: String,
    /// The file or directory, such as `/notes.md`.
    #[serde(default)]
    pub path: Option<String>,
    /// For `view` of a file: first and last line, counted from 1; a last line
    /// of `-1` means the end of the file.
    #[serde(default)]
    pub view_range: Option<Vec<i64>>,
    /// For `create`: the whole content.
    #[serde(default)]
    pub file_text: Option<String>,
    /// For `str_replace`: the exact text to replace, which must occur once.
    #[serde(default)]
    pub old_str: Option<String>,
    /// For `str_replace`: the replacement; nothing if left out.
    #[serde(default)]
    pub new_str: Option<String>,
    /// For `insert`: the line after which to insert, 0 for the start.
    #[serde(default)]
    pub insert_line: Option<i64>,
    /// For `insert`: the text to insert.
    #[serde(default)]
    pub insert_text: Option<String>,
    /// For `rename`: the current path.
    #[serde(default)]
    pub old_path: Option<String>,
    /// For `rename`: the new path.
    #[serde(default)]
    pub new_path: Option<String>,
}

/// What a path names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    File,
    Dir,
    Missing,
}

/// An entry below a listed directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Entry {
    /// Normal path.
    pub path: String,
    pub is_dir: bool,
    /// Bytes of a file; 0 for directories.
    pub size: u64,
}

/// Storage of files under normal paths that were already checked against
/// the prefixes. Errors are messages for the model.
pub(super) trait Store {
    fn kind(&self, path: &str) -> Result<Kind, String>;
    /// The text of a file, at most `max` bytes long.
    fn read(&self, path: &str, max: u64) -> Result<String, String>;
    /// Creates or replaces a file, with any missing parent directories.
    fn write(&mut self, path: &str, text: &str) -> Result<(), String>;
    /// Files and directories below `dir`, at any depth (within limits).
    fn walk(&self, dir: &str) -> Result<Vec<Entry>, String>;
    /// Removes a file or a directory with everything in it.
    fn delete(&mut self, path: &str) -> Result<(), String>;
    /// Moves a file or directory to a path that does not exist.
    fn rename(&mut self, from: &str, to: &str) -> Result<(), String>;
}

/// How commands run.
#[derive(Debug, Clone)]
pub(super) struct Rules {
    /// Whether this is the memory tool, which changes some messages.
    pub memory: bool,
    /// Normal paths below which the tool may work.
    pub prefixes: Vec<String>,
    pub max_file_size: u64,
    pub max_characters: Option<usize>,
}

impl Rules {
    /// The root or an allowed prefix, which cannot be deleted or moved.
    fn is_root(&self, path: &str) -> bool {
        path == "/" || self.prefixes.iter().any(|prefix| prefix == path)
    }

    fn checked(&self, raw: Option<&str>, name: &str) -> Result<String, String> {
        let raw = raw.ok_or_else(|| format!("Error: `{name}` is required"))?;
        let path = paths::normalize(raw)?;
        paths::allowed(&path, &self.prefixes)?;
        Ok(path)
    }

    fn fits(&self, path: &str, text: &str) -> Result<(), String> {
        if text.len() as u64 > self.max_file_size {
            return Err(too_large(path, self.max_file_size));
        }
        Ok(())
    }
}

/// The error for a file over the size limit.
pub(super) fn too_large(path: &str, max: u64) -> String {
    format!("Error: the file {path} is larger than the limit of {max} bytes")
}

/// Runs one command; the error is shown to the model as a failed call.
pub(super) fn run(
    store: &mut dyn Store,
    args: &EditorArgs,
    rules: &Rules,
) -> Result<String, String> {
    match args.command.as_str() {
        "view" => view(store, args, rules),
        "create" => create(store, args, rules),
        "str_replace" => str_replace(store, args, rules),
        "insert" => insert(store, args, rules),
        "delete" => delete(store, args, rules),
        "rename" => rename(store, args, rules),
        "undo_edit" => Err("Error: `undo_edit` is not supported by this tool version".into()),
        other => Err(format!("Error: unknown command `{other}`")),
    }
}

fn required<'a>(value: Option<&'a str>, name: &str) -> Result<&'a str, String> {
    value.ok_or_else(|| format!("Error: `{name}` is required"))
}

fn view(store: &mut dyn Store, args: &EditorArgs, rules: &Rules) -> Result<String, String> {
    let path = rules.checked(args.path.as_deref(), "path")?;
    match store.kind(&path)? {
        Kind::Dir => listing(store, &path),
        // An empty memory directory is not an error.
        Kind::Missing if rules.is_root(&path) => {
            Ok(format!("{}\n{}\t{path}", header(&path), human(0)))
        }
        Kind::Missing => {
            Err(format!("The path {path} does not exist. Please provide a valid path."))
        }
        Kind::File => {
            let text = store.read(&path, rules.max_file_size)?;
            let lines = file_lines(&text);
            if lines.len() > MAX_LINES {
                return Err(format!("File {path} exceeds maximum line limit of 999,999 lines."));
            }
            let (start, end) = range(args.view_range.as_deref(), lines.len())?;
            let mut body = numbered(&lines, start, end);
            if let Some(max) = rules.max_characters
                && let Some((cut, _)) = body.char_indices().nth(max)
            {
                body.truncate(cut);
                body.push_str("\n... the view was truncated; use `view_range` to see more");
            }
            Ok(format!("Here's the content of {path} with line numbers:{body}"))
        }
    }
}

/// First and last line, counted from 1, of a view.
fn range(view_range: Option<&[i64]>, count: usize) -> Result<(usize, usize), String> {
    let Some(view_range) = view_range else { return Ok((1, count)) };
    let &[start, end] = view_range else {
        return Err("Error: `view_range` must be two numbers, such as [1, 10]".into());
    };
    let invalid = || {
        Err(format!(
            "Error: Invalid `view_range` parameter: [{start}, {end}]. The file has {count} lines."
        ))
    };
    let Ok(start) = usize::try_from(start) else { return invalid() };
    if start == 0 || start > count.max(1) {
        return invalid();
    }
    let end = match end {
        -1 => count,
        end => match usize::try_from(end) {
            Ok(end) if end >= start => end.min(count),
            _ => return invalid(),
        },
    };
    Ok((start, end))
}

/// The lines of a text, without the empty one after a final line break.
fn file_lines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    text.strip_suffix('\n').unwrap_or(text).split('\n').collect()
}

/// Lines `start..=end` (from 1) with their numbers, each after a line break.
fn numbered(lines: &[&str], start: usize, end: usize) -> String {
    let mut out = String::new();
    for (index, line) in lines.iter().enumerate().take(end).skip(start.saturating_sub(1)) {
        out.push_str(&format!("\n{:>6}\t{}", index + 1, line.trim_end_matches('\r')));
    }
    out
}

/// The lines `first..=last` of an edited file and some around them.
fn snippet(path: &str, text: &str, first: usize, last: usize) -> String {
    let lines = file_lines(text);
    let start = first.saturating_sub(SNIPPET_CONTEXT).max(1);
    let end = (last + SNIPPET_CONTEXT).min(lines.len());
    format!(
        "\nHere's the result of running `cat -n` on a snippet of {path}:{}",
        numbered(&lines, start, end)
    )
}

fn header(path: &str) -> String {
    format!(
        "Here're the files and directories up to {LIST_DEPTH} levels deep in {path}, excluding \
         hidden items and node_modules:"
    )
}

/// Sizes the way `du -h` shows them.
fn human(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["K", "M", "G", "T"];
    if bytes < 1024 {
        return format!("{bytes}B");
    }
    let mut size = bytes as f64 / 1024.0;
    let mut unit = 0;
    while size >= 1024.0 && unit + 1 < UNITS.len() {
        size /= 1024.0;
        unit += 1;
    }
    format!("{size:.1}{}", UNITS[unit])
}

fn listing(store: &dyn Store, dir: &str) -> Result<String, String> {
    let mut entries: Vec<Entry> = store
        .walk(dir)?
        .into_iter()
        .filter(|entry| {
            let relative = relative(&entry.path, dir);
            !relative.split('/').any(|part| part.starts_with('.') || part == "node_modules")
        })
        .collect();
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    let mut sizes: BTreeMap<&str, u64> = BTreeMap::new();
    let mut total = 0;
    for file in entries.iter().filter(|entry| !entry.is_dir) {
        total += file.size;
        for directory in entries.iter().filter(|entry| entry.is_dir) {
            if paths::under(&file.path, &directory.path) {
                *sizes.entry(directory.path.as_str()).or_default() += file.size;
            }
        }
    }
    let mut out = format!("{}\n{}\t{dir}", header(dir), human(total));
    let shown = entries.iter().filter(|e| relative(&e.path, dir).split('/').count() <= LIST_DEPTH);
    for entry in shown {
        let size = if entry.is_dir {
            sizes.get(entry.path.as_str()).copied().unwrap_or(0)
        } else {
            entry.size
        };
        out.push_str(&format!("\n{}\t{}", human(size), entry.path));
    }
    Ok(out)
}

/// A path below `dir`, without it.
fn relative<'a>(path: &'a str, dir: &str) -> &'a str {
    path.strip_prefix(dir).unwrap_or(path).trim_start_matches('/')
}

fn create(store: &mut dyn Store, args: &EditorArgs, rules: &Rules) -> Result<String, String> {
    let path = rules.checked(args.path.as_deref(), "path")?;
    let text = required(args.file_text.as_deref(), "file_text")?;
    if rules.is_root(&path) || store.kind(&path)? == Kind::Dir {
        return Err(format!("Error: {path} is a directory"));
    }
    no_file_above(store, &path)?;
    rules.fits(&path, text)?;
    store.write(&path, text)?;
    Ok(format!("File created successfully at: {path}"))
}

/// Fails if a directory that `path` would be in is a file.
fn no_file_above(store: &dyn Store, path: &str) -> Result<(), String> {
    let mut parent = path;
    while let Some((above, _)) = parent.rsplit_once('/') {
        if above.is_empty() {
            break;
        }
        if store.kind(above)? == Kind::File {
            return Err(format!("Error: {above} is a file, not a directory"));
        }
        parent = above;
    }
    Ok(())
}

/// Line, counted from 1, of a byte offset.
fn line_of(text: &str, offset: usize) -> usize {
    text[..offset].matches('\n').count() + 1
}

fn edited(rules: &Rules, path: &str) -> String {
    if rules.memory {
        "The memory file has been edited.".into()
    } else {
        format!("The file {path} has been edited.")
    }
}

fn str_replace(store: &mut dyn Store, args: &EditorArgs, rules: &Rules) -> Result<String, String> {
    let path = rules.checked(args.path.as_deref(), "path")?;
    let old = required(args.old_str.as_deref(), "old_str")?;
    if old.is_empty() {
        return Err("Error: `old_str` must not be empty".into());
    }
    if store.kind(&path)? != Kind::File {
        return Err(format!("Error: The path {path} does not exist. Please provide a valid path."));
    }
    let text = store.read(&path, rules.max_file_size)?;
    let found: Vec<usize> = text.match_indices(old).map(|(at, _)| at).collect();
    let at = match found.as_slice() {
        [] => {
            return Err(format!(
                "No replacement was performed, old_str `{old}` did not appear verbatim in {path}."
            ));
        }
        [at] => *at,
        many => {
            let lines: BTreeSet<usize> = many.iter().map(|at| line_of(&text, *at)).collect();
            let lines: Vec<String> = lines.iter().map(ToString::to_string).collect();
            return Err(format!(
                "No replacement was performed. Multiple occurrences of old_str `{old}` in lines: \
                 {}. Please ensure it is unique",
                lines.join(", ")
            ));
        }
    };
    let new = args.new_str.as_deref().unwrap_or_default();
    let result = format!("{}{new}{}", &text[..at], &text[at + old.len()..]);
    rules.fits(&path, &result)?;
    store.write(&path, &result)?;
    let first = line_of(&text, at);
    let last = first + new.matches('\n').count();
    Ok(format!("{}{}", edited(rules, &path), snippet(&path, &result, first, last)))
}

fn insert(store: &mut dyn Store, args: &EditorArgs, rules: &Rules) -> Result<String, String> {
    let path = rules.checked(args.path.as_deref(), "path")?;
    let line = args.insert_line.ok_or("Error: `insert_line` is required")?;
    // Older versions of the tool called it `new_str`.
    let new = required(args.insert_text.as_deref().or(args.new_str.as_deref()), "insert_text")?;
    if store.kind(&path)? != Kind::File {
        return Err(format!("Error: The path {path} does not exist"));
    }
    let text = store.read(&path, rules.max_file_size)?;
    let pieces: Vec<&str> = text.split_inclusive('\n').collect();
    let count = pieces.len();
    let at = match usize::try_from(line) {
        Ok(at) if at <= count => at,
        _ => {
            return Err(format!(
                "Error: Invalid `insert_line` parameter: {line}. It should be within the range \
                 of lines of the file: [0, {count}]"
            ));
        }
    };
    let mut before = pieces[..at].concat();
    let after = pieces[at..].concat();
    if !before.is_empty() && !before.ends_with('\n') {
        before.push('\n');
    }
    let mut middle = new.to_owned();
    // A final line break of the file stays one.
    if (!after.is_empty() || text.ends_with('\n')) && !middle.ends_with('\n') {
        middle.push('\n');
    }
    let result = format!("{before}{middle}{after}");
    rules.fits(&path, &result)?;
    store.write(&path, &result)?;
    let added = file_lines(&middle).len().max(1);
    Ok(format!("The file {path} has been edited.{}", snippet(&path, &result, at + 1, at + added)))
}

fn delete(store: &mut dyn Store, args: &EditorArgs, rules: &Rules) -> Result<String, String> {
    let path = rules.checked(args.path.as_deref(), "path")?;
    if rules.is_root(&path) {
        return Err(format!("Error: Cannot delete the {path} directory itself"));
    }
    if store.kind(&path)? == Kind::Missing {
        return Err(format!("Error: The path {path} does not exist"));
    }
    store.delete(&path)?;
    Ok(format!("Successfully deleted {path}"))
}

fn rename(store: &mut dyn Store, args: &EditorArgs, rules: &Rules) -> Result<String, String> {
    let old = rules.checked(args.old_path.as_deref(), "old_path")?;
    let new = rules.checked(args.new_path.as_deref(), "new_path")?;
    if rules.is_root(&old) {
        return Err(format!("Error: Cannot rename the {old} directory itself"));
    }
    if store.kind(&old)? == Kind::Missing {
        return Err(format!("Error: The path {old} does not exist"));
    }
    if rules.is_root(&new) || store.kind(&new)? != Kind::Missing {
        return Err(format!("Error: The destination {new} already exists"));
    }
    if paths::under(&new, &old) {
        return Err(format!("Error: Cannot move {old} into itself"));
    }
    no_file_above(store, &new)?;
    store.rename(&old, &new)?;
    Ok(format!("Successfully renamed {old} to {new}"))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn sizes_are_human() {
        assert_eq!(human(0), "0B");
        assert_eq!(human(1536), "1.5K");
        assert_eq!(human(3 << 20), "3.0M");
    }

    #[test]
    fn ranges_are_checked() {
        assert_eq!(range(None, 5).unwrap(), (1, 5));
        assert_eq!(range(Some(&[2, -1]), 5).unwrap(), (2, 5));
        assert_eq!(range(Some(&[2, 9]), 5).unwrap(), (2, 5));
        assert_eq!(range(Some(&[1, -1]), 0).unwrap(), (1, 0));
        for bad in [&[0, 2][..], &[3, 2], &[6, -1], &[1]] {
            assert!(range(Some(bad), 5).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn lines_ignore_the_final_break() {
        assert_eq!(file_lines("a\nb\n"), ["a", "b"]);
        assert_eq!(file_lines("a\n\n"), ["a", ""]);
        assert!(file_lines("").is_empty());
    }
}
