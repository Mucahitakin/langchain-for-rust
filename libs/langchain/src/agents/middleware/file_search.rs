//! Searching files under a directory, Python's `FilesystemFileSearchMiddleware`.

use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use async_trait::async_trait;
use langchain_core::{Error, Result};
use regex::{Regex, RegexBuilder};
use schemars::JsonSchema;
use serde::Deserialize;

use super::Middleware;
use crate::agents::{AgentTool, FnAgentTool, ToolOutput, ToolRuntime};

/// Longest regular expression or glob accepted.
pub(super) const MAX_PATTERN_CHARS: usize = 1_000;
/// Memory a compiled pattern may use.
pub(super) const REGEX_SIZE_LIMIT: usize = 1 << 20;
/// Files looked at in one search at most, which bounds the work.
const MAX_FILES_VISITED: usize = 100_000;
/// Bytes looked at to tell binary files apart.
const BINARY_PROBE: usize = 8_192;
/// Longest line shown in `content` mode.
const MAX_LINE_CHARS: usize = 300;

/// Gives the agent `glob_search` and `grep_search` tools over one directory.
///
/// Paths are shown to the model relative to the directory, which appears as
/// `/`. Searches stay inside it: paths with `..` are rejected, and symbolic
/// links are followed only to files inside it (never to directories). Files
/// larger than [`max_file_size`](Self::max_file_size) and binary files (with a
/// zero byte near the start) are not searched for text. Regular expressions use
/// the `regex` crate, which runs in linear time, with a size limit.
///
/// The tools only read, so they need no approval.
#[derive(Debug, Clone)]
pub struct FileSearch {
    searcher: Arc<Searcher>,
}

#[derive(Debug, Clone)]
struct Searcher {
    root: PathBuf,
    max_results: usize,
    max_file_size: u64,
}

impl FileSearch {
    /// Searches the existing directory `root`, showing at most 100 results and
    /// reading files of at most 10 MiB.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref();
        let canonical = root.canonicalize().map_err(|e| {
            Error::Config(format!("cannot open the search root {}: {e}", root.display()))
        })?;
        if !canonical.is_dir() {
            return Err(Error::Config(format!("{} is not a directory", root.display())));
        }
        let searcher = Searcher { root: canonical, max_results: 100, max_file_size: 10 << 20 };
        Ok(Self { searcher: Arc::new(searcher) })
    }

    /// Sets how many results a search shows at most.
    #[must_use]
    pub fn max_results(self, max: usize) -> Self {
        self.change(|searcher| searcher.max_results = max.max(1))
    }

    /// Sets the largest file, in bytes, whose text is searched.
    #[must_use]
    pub fn max_file_size(self, bytes: u64) -> Self {
        self.change(|searcher| searcher.max_file_size = bytes)
    }

    fn change(self, edit: impl FnOnce(&mut Searcher)) -> Self {
        let mut searcher = Arc::unwrap_or_clone(self.searcher);
        edit(&mut searcher);
        Self { searcher: Arc::new(searcher) }
    }
}

#[derive(Deserialize, JsonSchema)]
struct GlobArgs {
    /// Glob such as `**/*.rs` or `src/*.{ts,tsx}`, relative to `path`.
    pattern: String,
    /// Directory to search, `/` being the root.
    #[serde(default)]
    path: Option<String>,
}

/// What `grep_search` shows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum OutputMode {
    /// Paths of files with a match.
    #[default]
    FilesWithMatches,
    /// Matching lines as `path:line:text`.
    Content,
    /// Matching lines per file as `path:count`.
    Count,
}

#[derive(Deserialize, JsonSchema)]
struct GrepArgs {
    /// Regular expression (Rust `regex` syntax).
    pattern: String,
    /// Directory to search, `/` being the root.
    #[serde(default)]
    path: Option<String>,
    /// Only files matching this glob, such as `*.py` or `*.{ts,tsx}`.
    #[serde(default)]
    include: Option<String>,
    /// `files_with_matches` (default), `content` or `count`.
    #[serde(default)]
    output_mode: Option<OutputMode>,
}

#[async_trait]
impl Middleware for FileSearch {
    fn name(&self) -> String {
        "FilesystemFileSearchMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        let searcher = Arc::clone(&self.searcher);
        let glob = FnAgentTool::new(
            "glob_search",
            "Finds files whose path matches a glob pattern, newest first.",
            move |args: GlobArgs, _: ToolRuntime| {
                let searcher = Arc::clone(&searcher);
                async move { answered(blocking(move || searcher.glob(&args)).await) }
            },
        )?;
        let searcher = Arc::clone(&self.searcher);
        let grep = FnAgentTool::new(
            "grep_search",
            "Searches the contents of files with a regular expression.",
            move |args: GrepArgs, _: ToolRuntime| {
                let searcher = Arc::clone(&searcher);
                async move { answered(blocking(move || searcher.grep(&args)).await) }
            },
        )?;
        Ok(vec![Arc::new(glob), Arc::new(grep)])
    }
}

/// Python's search tools answer the model with text such as `Invalid regex
/// pattern: ...` instead of failing.
fn answered(result: Result<String>) -> Result<ToolOutput> {
    ToolOutput::answer_tool_errors(result.map(ToolOutput::from))
}

async fn blocking(work: impl FnOnce() -> Result<String> + Send + 'static) -> Result<String> {
    tokio::task::spawn_blocking(work).await.map_err(|e| Error::Transport {
        message: format!("the search stopped: {e}"),
        retryable: false,
    })?
}

/// A file found by a walk.
struct Found {
    /// Relative to the searched directory, with `/`.
    relative: String,
    /// Relative to the root, with `/`, as shown to the model.
    shown: String,
    path: PathBuf,
}

impl Searcher {
    /// The directory a virtual path names, which must stay inside the root.
    fn resolve(&self, path: Option<&str>) -> Result<PathBuf> {
        let path = path.unwrap_or("/").trim();
        let relative = path.trim_start_matches(['/', '\\']);
        let mut joined = self.root.clone();
        for component in Path::new(relative).components() {
            match component {
                Component::Normal(part) => joined.push(part),
                Component::CurDir => {}
                _ => return Err(Error::Tool(format!("{path} leaves the search root"))),
            }
        }
        let canonical =
            joined.canonicalize().map_err(|_| Error::Tool(format!("{path} does not exist")))?;
        // Links can point anywhere.
        canonical
            .strip_prefix(&self.root)
            .map_err(|_| Error::Tool(format!("{path} leaves the search root")))?;
        if !canonical.is_dir() {
            return Err(Error::Tool(format!("{path} is not a directory")));
        }
        Ok(canonical)
    }

    /// Every file under `dir`, without leaving the root.
    fn walk(&self, dir: &Path) -> Vec<Found> {
        let mut found = Vec::new();
        let mut pending = vec![dir.to_path_buf()];
        let mut visited = 0;
        while let Some(current) = pending.pop() {
            let Ok(entries) = std::fs::read_dir(&current) else { continue };
            for entry in entries.flatten() {
                visited += 1;
                if visited > MAX_FILES_VISITED {
                    return found;
                }
                let Ok(kind) = entry.file_type() else { continue };
                let path = entry.path();
                if kind.is_dir() {
                    pending.push(path);
                    continue;
                }
                if kind.is_symlink() {
                    // Only to files inside the root; directories could loop.
                    let Ok(target) = path.canonicalize() else { continue };
                    if !target.starts_with(&self.root) || !target.is_file() {
                        continue;
                    }
                } else if !kind.is_file() {
                    continue;
                }
                let (Ok(relative), Ok(shown)) =
                    (path.strip_prefix(dir), path.strip_prefix(&self.root))
                else {
                    continue;
                };
                let (relative, shown) = (slashed(relative), format!("/{}", slashed(shown)));
                found.push(Found { relative, shown, path });
            }
        }
        found
    }

    fn glob(&self, args: &GlobArgs) -> Result<String> {
        let pattern = glob_regex(args.pattern.trim_start_matches('/'))?;
        let dir = self.resolve(args.path.as_deref())?;
        let mut hits: Vec<(SystemTime, String)> = self
            .walk(&dir)
            .into_iter()
            .filter(|found| pattern.is_match(&found.relative))
            .map(|found| {
                let modified = std::fs::metadata(&found.path).and_then(|m| m.modified());
                (modified.unwrap_or(SystemTime::UNIX_EPOCH), found.shown)
            })
            .collect();
        if hits.is_empty() {
            return Ok("No files found.".into());
        }
        hits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let lines = hits.into_iter().map(|(_, shown)| shown).collect();
        Ok(capped(lines, self.max_results))
    }

    fn grep(&self, args: &GrepArgs) -> Result<String> {
        if args.pattern.chars().count() > MAX_PATTERN_CHARS {
            return Err(Error::Tool("the pattern is too long".into()));
        }
        let pattern = RegexBuilder::new(&args.pattern)
            .size_limit(REGEX_SIZE_LIMIT)
            .dfa_size_limit(REGEX_SIZE_LIMIT)
            .build()
            .map_err(|e| Error::Tool(format!("invalid regular expression: {e}")))?;
        let include = args.include.as_deref().map(glob_regex).transpose()?;
        let mode = args.output_mode.unwrap_or_default();
        let dir = self.resolve(args.path.as_deref())?;
        let mut files = self.walk(&dir);
        files.sort_by(|a, b| a.shown.cmp(&b.shown));
        let mut lines = Vec::new();
        for found in files {
            if let (Some(include), Some(args_include)) = (&include, &args.include) {
                let subject = if args_include.contains('/') {
                    found.relative.as_str()
                } else {
                    found.relative.rsplit('/').next().unwrap_or_default()
                };
                if !include.is_match(subject) {
                    continue;
                }
            }
            let Some(text) = self.text(&found.path) else { continue };
            let matching: Vec<(usize, &str)> = text
                .lines()
                .enumerate()
                .filter(|(_, line)| pattern.is_match(line))
                .map(|(index, line)| (index + 1, line))
                .collect();
            if matching.is_empty() {
                continue;
            }
            match mode {
                OutputMode::FilesWithMatches => lines.push(found.shown),
                OutputMode::Count => lines.push(format!("{}:{}", found.shown, matching.len())),
                OutputMode::Content => {
                    for (number, line) in matching {
                        lines.push(format!("{}:{number}:{}", found.shown, shortened(line)));
                    }
                }
            }
            // Enough to know that there are more.
            if lines.len() > self.max_results {
                break;
            }
        }
        if lines.is_empty() {
            return Ok("No matches found.".into());
        }
        Ok(capped(lines, self.max_results))
    }

    /// Text of a file small enough and not binary.
    fn text(&self, path: &Path) -> Option<String> {
        let size = std::fs::metadata(path).ok()?.len();
        if size > self.max_file_size {
            return None;
        }
        let mut bytes = Vec::new();
        std::fs::File::open(path).ok()?.take(self.max_file_size).read_to_end(&mut bytes).ok()?;
        if bytes[..bytes.len().min(BINARY_PROBE)].contains(&0) {
            return None;
        }
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }
}

fn slashed(path: &Path) -> String {
    let parts: Vec<String> =
        path.components().map(|part| part.as_os_str().to_string_lossy().into_owned()).collect();
    parts.join("/")
}

pub(super) fn shortened(line: &str) -> String {
    let line = line.trim_end_matches('\r');
    match line.char_indices().nth(MAX_LINE_CHARS) {
        Some((end, _)) => format!("{}...", &line[..end]),
        None => line.to_owned(),
    }
}

pub(super) fn capped(mut lines: Vec<String>, max: usize) -> String {
    let more = lines.len().saturating_sub(max);
    lines.truncate(max);
    let mut text = lines.join("\n");
    if more > 0 {
        text.push_str("\n... more results were left out; narrow the search");
    }
    text
}

/// A glob as an anchored regular expression over `/`-separated paths: `*`
/// and `?` stay within a path segment, `**` crosses segments, `[...]` is a
/// class (`[!...]` negated) and `{a,b}` an alternative.
pub(crate) fn glob_regex(glob: &str) -> Result<Regex> {
    if glob.chars().count() > MAX_PATTERN_CHARS {
        return Err(Error::Tool("the pattern is too long".into()));
    }
    let chars: Vec<char> = glob.chars().collect();
    let body = translate(&chars);
    RegexBuilder::new(&format!("^{body}$"))
        .size_limit(REGEX_SIZE_LIMIT)
        .dfa_size_limit(REGEX_SIZE_LIMIT)
        .build()
        .map_err(|e| Error::Tool(format!("invalid glob: {e}")))
}

fn translate(chars: &[char]) -> String {
    let mut out = String::new();
    let mut index = 0;
    while let Some(&c) = chars.get(index) {
        index += 1;
        match c {
            '*' if chars.get(index) == Some(&'*') => {
                index += 1;
                if chars.get(index) == Some(&'/') {
                    index += 1;
                    out.push_str("(?:.*/)?");
                } else {
                    out.push_str(".*");
                }
            }
            '*' => out.push_str("[^/]*"),
            '?' => out.push_str("[^/]"),
            '[' => match chars[index..].iter().skip(1).position(|&c| c == ']') {
                Some(offset) => {
                    let class = &chars[index..index + 1 + offset];
                    index += offset + 2;
                    out.push('[');
                    let (negated, class) = match class.split_first() {
                        Some(('!' | '^', rest)) => (true, rest),
                        _ => (false, class),
                    };
                    if negated {
                        out.push('^');
                    }
                    for &c in class {
                        if matches!(c, '\\' | '[' | ']' | '^' | '&' | '~') {
                            out.push('\\');
                        }
                        out.push(c);
                    }
                    out.push(']');
                }
                None => out.push_str(r"\["),
            },
            '{' => match closing_brace(&chars[index..]) {
                Some(end) => {
                    let alternatives = split_alternatives(&chars[index..index + end]);
                    index += end + 1;
                    let translated: Vec<String> =
                        alternatives.iter().map(|alt| translate(alt)).collect();
                    out.push_str(&format!("(?:{})", translated.join("|")));
                }
                None => out.push_str(r"\{"),
            },
            '\\' => {
                if let Some(&next) = chars.get(index) {
                    index += 1;
                    out.push_str(&regex::escape(&next.to_string()));
                }
            }
            other => out.push_str(&regex::escape(&other.to_string())),
        }
    }
    out
}

fn closing_brace(chars: &[char]) -> Option<usize> {
    let mut depth = 0usize;
    for (index, &c) in chars.iter().enumerate() {
        match c {
            '{' => depth += 1,
            '}' if depth == 0 => return Some(index),
            '}' => depth -= 1,
            _ => {}
        }
    }
    None
}

fn split_alternatives(chars: &[char]) -> Vec<&[char]> {
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0usize, 0);
    for (index, &c) in chars.iter().enumerate() {
        match c {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(&chars[start..index]);
                start = index + 1;
            }
            _ => {}
        }
    }
    parts.push(&chars[start..]);
    parts
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::glob_regex;

    #[test]
    fn globs_follow_path_segments() {
        let cases = [
            ("*.rs", "main.rs", true),
            ("*.rs", "src/main.rs", false),
            ("**/*.rs", "main.rs", true),
            ("**/*.rs", "src/a/main.rs", true),
            ("src/**", "src/a/b", true),
            ("*.{ts,tsx}", "a.tsx", true),
            ("*.{ts,tsx}", "a.js", false),
            ("file?.txt", "file1.txt", true),
            ("[!a]*", "abc", false),
            ("[a-c]x", "bx", true),
            ("a.b", "axb", false),
        ];
        for (glob, path, expected) in cases {
            assert_eq!(glob_regex(glob).unwrap().is_match(path), expected, "{glob} {path}");
        }
    }
}
